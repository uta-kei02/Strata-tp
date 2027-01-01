// What M2a does with the spare card: budget its arena, fill it with the hottest experts host RAM holds, and prove the
// copy (and the card's own code) before anything depends on it. l2_offload.hpp says why the tier exists.
#include "l2_offload.hpp"
#include "l2_reserve.hpp"   // Step 8z M3 column 4: one formula for the tier's free-memory reservation
#include "l2_dyn_shape.hpp"     // Step 8z M3 column 4: how big one re-lay may be, given the evidence one look has
#include "l2_defer.hpp"        // Step 8z M3b: this tier's OWN later asks, so its reservation is a promise and not a moment

#include "model.hpp"
#include "expert_fill.hpp"
#include "../../tpopt/tp_opt.hpp"
#include "l2_dec.hpp"
#include "l2_banks.hpp"
#include "l2_bank_pick.hpp"   // Step 8z Phase O1: the seat fill's knobs and its pure planner, read here so the engine
                              // and tools/l2_bank_pick_test.cpp answer the same question from one parser
#include "l2_fold.hpp"
#include "l4_bank.hpp"   // FNX_L4_BANK_FILL: an arena row the ledger says a cut bank holds comes out of one pread, not out of the mother ship
#include "l2_fill_order.hpp"
#include "l3_pool.hpp"   // Step 8z B-1: one line a look says what the page-locked cold pools are still holding
#include "l2_naturalize.hpp"
#include "l2_pf.hpp"
#include "l2_q2_core.hpp"
#include "l2_table_guard.hpp"
#include "l2_relay_undo.hpp"
#include "delta_fold.hpp"   // Step 8z: which resident rows the fold ledger is carrying a difference for
#include "load_trace.hpp"
#include "zero_boot.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace fnx {
namespace l2 {

namespace {

// The host half of the fold used to be written here. It lives in l2_fold.hpp now, where a CPU desk can drive it
// against the shape it had before without pulling CUDA into the test; the names come in as they were, so the four
// call sites and the arena's own Seg list read exactly as they did.
using fold::Piece;
using fold::HostSeg;
using fold::host_fold;
using fold::host_fold_all;

// FNX_L2_BANK_MIB: how many bank leases are holding the tier right now (see l2_offload.hpp). An int, not a bool:
// hand-backs nest (a promote that re-takes a bank an inner demote released), and the traders must stay down until
// the outermost one is done. The shared mutex is relay_picks' own - taking it here is what drains a trade already in
// flight, and only the two lock hand-offs, never a hold across the hand-back.
std::atomic<int> banks_lease{0};
std::mutex banks_lease_mu;

constexpr double GIB = 1024.0 * 1024.0 * 1024.0;
constexpr size_t MIB = 1u << 20;
constexpr size_t PROBE_PAGE_BYTES = 64 * MIB;    // the pageable compare, so the pinned number can be read against it
constexpr size_t PROBE_D2H_BYTES = 256 * MIB;    // arena -> pinned host
constexpr size_t PROBE_XDEV_BYTES = 32 * MIB;    // FNX_L2_DYN: one cross-context read and one write of a RAM copy
constexpr size_t PROBE_RAW_BYTES = 64 * 1024;    // the same block by its raw host address, with no mapped name
constexpr size_t RELAY_STASH_MAX_BYTES = 512 * MIB;   // M3-2 step 1: the most one re-lay may park in page-locked scratch

// the arena half of a piece: the same bytes as they sit on the card
struct Seg {
    unsigned long long off, len;
};

// A fold request carries one card's slice: one segment when gate|up and down sit next to each other in RAM, two
// when they do not. Nothing else has more than that, so a batch never has to grow.
constexpr int kFoldSegCap = NCARD * 2;

// The fold both sides agree on: every 4-byte little-endian word of a byte range added (mod 2^64) and xored, plus the
// bytes a whole word does not cover, each added and xored as itself. Both operations commute, so the host may walk a
// range in order over as many threads as it likes while the card takes the words strided by thread: they land on the
// same pair as long as each byte is covered once, which is what the segment list (not the arena's padding) decides.
__global__ void k_fold_one(const char* arena, const Seg* segs, int nseg, unsigned long long* out) {
    __shared__ unsigned long long red[2];
    if (threadIdx.x == 0) { red[0] = 0; red[1] = 0; }
    __syncthreads();
    unsigned long long s = 0, x = 0;
    for (int i = blockIdx.x; i < nseg; i += gridDim.x) {
        const Seg g = segs[i];
        const unsigned char* p = (const unsigned char*) (arena + g.off);
        const unsigned long long nw = g.len >> 2, tail = g.len & 3;
        for (unsigned long long w = threadIdx.x; w < nw; w += blockDim.x) {
            const unsigned long long v = (unsigned long long) p[4 * w] | ((unsigned long long) p[4 * w + 1] << 8) |
                                         ((unsigned long long) p[4 * w + 2] << 16) | ((unsigned long long) p[4 * w + 3] << 24);
            s += v;
            x ^= v;
        }
        if ((unsigned long long) threadIdx.x < tail) {
            const unsigned long long v = p[4 * nw + threadIdx.x];
            s += v;
            x ^= v;
        }
    }
    atomicAdd(&red[0], s);
    atomicXor(&red[1], x);
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicAdd(out, red[0]);
        atomicXor(out + 1, red[1]);
    }
}

inline double seconds_since(const std::chrono::steady_clock::time_point& t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Fold the arena's side of a byte range: one segment, the tier's own kernel, the same pair of numbers host_fold()
// comes up with for the host's side of the same bytes. FNX_L2_DYN_VERIFY runs it on both sides of a re-lay
// (docs/m3_plan.md sec.9.11); the caller stands in the tier's context and owns dseg / dfold.
bool arena_fold(const char* arena, unsigned long long off, size_t len, Seg* dseg, unsigned long long* dfold,
                unsigned long long& sum, unsigned long long& xr) {
    const Seg sg{off, (unsigned long long) len};
    if (cudaMemset(dfold, 0, 2 * sizeof(unsigned long long)) != cudaSuccess) return false;
    if (cudaMemcpy(dseg, &sg, sizeof sg, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    k_fold_one<<<1024, 256>>>(arena, dseg, 1, dfold);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaDeviceSynchronize() != cudaSuccess) return false;
    unsigned long long out[2] = {0, 0};
    if (cudaMemcpy(out, dfold, sizeof out, cudaMemcpyDeviceToHost) != cudaSuccess) return false;
    sum = out[0];
    xr = out[1];
    return true;
}

// A fold the card can run in a batch: one buffer's name and the segments of it to read. Same layout the kernel takes.
struct FoldReq {
    const char* dev = nullptr;
    Seg segs[kFoldSegCap];
    int nseg = 0;
};

// Which end of a copy disagreed, on which row of which layer of which card, and both pairs of numbers. A stop
// nobody can explain is worth less than no stop at all.
void verify_say(const char* stage, int layer, int card, long long row, unsigned long long es, unsigned long long ex,
                unsigned long long gs, unsigned long long gx) {
    std::fprintf(stderr,
                 "fnx: l2: 2q: verify: stage=%s layer=%d card=%d row=%lld expected=%016llx/%016llx got=%016llx/%016llx\n",
                 stage, layer, card, row, es, ex, gs, gx);
}

// The one question a 1-for-1 re-lay has to ask: are these two layers described alike on every card, so the bytes a
// newcomer sends are the bytes the victim's arena row holds? The pool's row layout (dn_off, slot_bytes) and the host
// row's two strides (gate|up, down) answer it, four numbers per card, and nothing else may. The dry-run and the
// re-lay build the key here so they can never drift apart (docs/m3_plan.md sec.9.8).
std::vector<unsigned long long> shape_key(Model& m, int l) {
    std::vector<unsigned long long> k;
    if (l < 0 || l >= NL) return k;
    k.reserve((size_t) NCARD * 4);
    for (int t = 0; t < NCARD; ++t) {
        const CardW& cw = m.cards[(size_t) t];
        const int p = cw.ec.pool_of[l];
        if (p < 0 || p >= EC_POOLS) {
            k.clear();
            return k;
        }
        k.push_back((unsigned long long) cw.ec.dn_off[p]);
        k.push_back((unsigned long long) cw.ec.slot_bytes[p]);
        k.push_back((unsigned long long) cw.L[(size_t) l].gu_e_stride);
        k.push_back((unsigned long long) cw.L[(size_t) l].down_e_stride);
    }
    return k;
}

// The tier's context for the length of one block. l2_dec.cu has its own guard for the same job; this file's probes
// run inside setup and drop_host, which already switch devices themselves, so it keeps a separate one. The device
// only goes back when the switch worked, so a failed switch cannot leave the caller standing on the wrong card.
struct OnDevice {
    int prev = 0;
    bool ok = false;
    explicit OnDevice(int d) {
        if (cudaGetDevice(&prev) != cudaSuccess) prev = d;
        ok = cudaSetDevice(d) == cudaSuccess;
    }
    ~OnDevice() {
        if (ok) cudaSetDevice(prev);
    }
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;
};

// M2b-1's envelope split, lifted out of setup() so FNX_L2_DIRECT_LOAD can settle the same two sizes before the
// loader pins a byte. The arithmetic is what setup() has always done: what one layer has to stream is the share of
// its experts the arena will not hold, and that share depends on the arena, so the two sizes are settled together -
// each round a bigger slot shrinks the arena, which needs a bigger slot, and six rounds is where it lands.
// `arena_gib` comes in as the whole cap and leaves as what the arena may keep; the result is one streamed slot.
size_t stage_envelope(double budget, double cap_gib, const std::vector<size_t>& per_layer, long long floor_mib,
                      double& arena_gib) {
    size_t per_layer_max = 0, all_b = 0;
    for (size_t b : per_layer) {
        all_b += b;
        if (b > per_layer_max) per_layer_max = b;
    }
    const double floor_gib = (double) floor_mib / 1024.0;
    size_t slot = 0;
    for (int it = 0; it < 6; ++it) {
        const double all_gib = (double) all_b / GIB;
        const double ram_share = all_gib > arena_gib ? 1.0 - arena_gib / all_gib : 0.0;   // what stays in RAM, and so must stream
        double one = (double) per_layer_max / GIB * ram_share;
        if (one < floor_gib) one = floor_gib;   // an operator who named FNX_L2_PF_STAGE_MIB gets at least that
        const double room = (budget - 2.0) / 2.0;   // two slots, with 2 GiB of arena still standing
        if (one > room) one = room;
        size_t s = one > 0.0 ? (size_t) ((((size_t) (one * GIB)) + MIB - 1) / MIB * MIB) : 0;
        double left = budget - 2.0 * ((double) s / GIB);
        if (left < 2.0) {
            s = 0;   // not even the floor fits next to a 2 GiB arena: the arena keeps the envelope, nothing streams
            left = budget;
        }
        const double a = cap_gib < left ? cap_gib : left;
        const double diff = a > arena_gib ? a - arena_gib : arena_gib - a;
        if (s == slot && diff < 0.002) break;
        slot = s;
        arena_gib = a;
    }
    return slot;
}

// Step 8z M3b (src/l2_defer.hpp): tier 2 of the reservation contract. expert_budget_gib() answers "free, minus the
// reservation" -- a true statement about ONE MOMENT, printed as if it held for the life of the process. Everything
// this tier wires after that moment asked the same card without ever looking at it:
//   * l2_pf.cu's run table (:949) and its NCARD x 2 x PF_PIPE_MAX expert maps (:959), the difference fold's store,
//     basis and four entry tables (:1240-:1268), and one prompt chunk's row buffers in alloc_rows() (:589-:640);
//   * l2_dec.cu's open() (engine.cu:888): blob / xq / gu / part (:775-:778), one expert table pair per card (:824),
//     the per-card batch windows (:889-:892) and the folded-window tables (:214-:216);
//   * this file's own lazy asks: a probe scratch that halves down to 1 MiB (:3401) and the FNX_L2_DYN_VERIFY pair
//     (:4321-:4322).
// Every one of those is a halve-and-retry loop that stops when the DRIVER says no, never when the reservation does.
// That is how the 8010's boot printed "1.50 GiB kept" and answered Codex with 1,174 MiB free - 362 MiB under the
// floor tools/l8b2_idle_loop.py will not start a round under (logs/tmp/s8z_gen_m3_systest_report.md sec.6-2).
//
// The two halves of the deferred demand are treated differently, because they are different kinds of ask. The parts
// that are not negotiable are SUMMED here and taken out of the envelope the arena and its streamed slots share, so a
// tier that reserved room for itself never finds its own arena standing on it. One prompt chunk's row buffers are
// reserved HERE as well (M3b-2): setup's alloc_rows() takes them BEFORE `reserve: settled` prints, so a chunk left
// outside the reservation is a floor breach on the very next pass - which is the boot that died at prefill.cu:735
// `hc read: out of memory` (l2_defer.hpp's header names the log). What stays negotiable, and bounded by l2_pf.cu's
// TierRoom, is asking DOWN below that chunk: a tier with a small chunk answers with a small chunk.
// With FNX_L2_DEFER_CONTRACT=0 - which is what classic always is, through contract_on() - this returns `budget`
// untouched, so the envelope, the bytes and the log line are what every build before this one had.
double tier_envelope(double total_gib, double free_gib, double reserve_gib, double budget_gib, const Model& m,
                     bool announce) {
    const bool on = fnx::l2defer::contract_on();
    if (!on) return budget_gib;
    bool assumed = false;
    const size_t rows_b = pf::deferred_rows_bytes(m, pf::kDefaultPfRows, &assumed);   // one prompt chunk: reserved,
                                                                                      // its halves are what TierRoom bounds
    const size_t fold_b = pf::deferred_fold_bytes();
    const size_t table_b = pf::deferred_table_bytes();
    const size_t dec_b = dec::deferred_bytes(m);
    const size_t misc_b = MIB + sizeof(Seg) + 2 * sizeof(unsigned long long);   // this file's own two asks
    const fnx::l2defer::Demand d = fnx::l2defer::demand(total_gib, fold_b, table_b, dec_b, misc_b, rows_b, assumed);
    const double env = fnx::l2defer::envelope_after(budget_gib, d, on);
    if (announce)
        std::fprintf(stderr, "%s%c", fnx::l2defer::line(total_gib, free_gib, reserve_gib, budget_gib, env, d,
                                                        fnx::l2defer::overdrawn(budget_gib, d, on)).c_str(), 10);
    return env;
}

// (tp-opt) every split card must have a decode pick map before the tier may take work over (M3-3's drop) or hand
// bytes back and forth (its re-lay). Asking for card 1 by name made both of them impossible on strata-split-1,
// where Model::cards holds one card and dec::map(1) answers null for a card that does not exist.
bool dec_maps() {
    for (int t = 0; t < NCARD; ++t)
        if (!dec::map(t)) return false;
    return true;
}

// ------------------------------------------------------------------ Step 8z Phase O1 (2): a seat that owns nobody, and who hands it bytes
//
// A demote that priced a row clean, and the promote that hands those banks back in mode="empty", leave the arena
// holding mapped memory that owns nobody. Two kinds of seat come out of that, and only one of them is anybody's to
// fill:
//
//   * a row THIS lease parked still has its record in s.out, and banks::refill_parked() owns its return -- that
//     stays the priority, because the RAM held for it is being paid for right now;
//   * a span nobody owns at all -- the tail the idle refill's cursor walked past, and every span whose record went
//     stale (drop_stale()) while its expert was answered from L3 -- had no filler at all. refill_parked() walks the
//     parked list and never looks here, and a point policy's trade needs a VICTIM, so an unowned seat waited for a
//     colder expert to be thrown out of the tier before a hotter one could move in. seats_free() counts the first
//     kind, which is why a caller must not gate on it: the arena tail answers 0 there and is still a seat.
//
// fill_empty_seats() is the one call the three standstills make: a pass boundary's re-lay (before its 1-for-1
// trade), a 2Q round (before its trade), and the idle refill. banks::fill_seats() decides WHERE a row goes --
// hottest first, the smallest seat that fits, seated rows and parked spans both left alone, rows and bytes both
// capped -- and the three functions below decide WHAT it can hand over cheaply: the L3 pool's page-locked row,
// asked with peek() and never with ensure(). ensure() would spend the pool's bound on a row nobody has decoded yet,
// and that bound is the decode's (l3_pool.hpp's peek comment is the same rule the prompt pass follows). A row the
// pool is not holding falls through, inside fill_seats(), to the model's own file or its cut bank -- the bytes are
// read ONCE, into the copy, and never through a host duplicate. The copy into the arena is always a cudaMemcpy:
// a bank is mapped with CU_MEM_LOCATION_TYPE_DEVICE and no host access at all (l2_banks.cu:173-192), so writing it
// from the CPU is not slow, it is a wrong answer.
//
// Three doors, every one of them shut for a run that did not ask for this:
//   * banks::enabled() -- with FNX_L2_BANK_MIB=0 (the default) there is no banked arena and not one branch moves;
//   * banks::seat_fill_on() -- FNX_L2_SEAT_FILL, whose default is fnx::zero_boot(), so a classic run never gets here;
//   * banks_lease -- a borrower holds banks, the bank table is being rewritten under that lease, and the native
//     bake closes the same way (l2_naturalize.hpp:602-617). fill_seats() asks again under its own try_lock, so a
//     demote or promote mid-crossing is skipped rather than waited on: the lock order stays lease -> table, and this
//     function never takes the lease's mutex itself.
ColdPool* seat_pool(void* ctx, int layer, int card) {
    if (!ctx || layer < 0 || layer >= NL || card < 0 || card >= NCARD) return nullptr;
    Model& m = *static_cast<Model*>(ctx);
    const CardW& cw = m.cards[(size_t) card];
    if ((size_t) layer >= cw.cold_pool.size()) return nullptr;
    ColdPool* cp = cw.cold_pool[(size_t) layer].get();
    return cp && cp->pool ? cp : nullptr;
}

// The pool's row, pinned for exactly as long as the copy reads it. Null means "not here right now" -- never a claim,
// never a build, never a victim -- which is what keeps a seat fill from being a second page-locked copy of the model.
const char* pool_row_for_seat(void* ctx, int layer, int expert, int card, size_t* bytes) {
    if (bytes) *bytes = 0;
    ColdPool* cp = seat_pool(ctx, layer, card);
    if (!cp) return nullptr;
    const char* row = nullptr;
    if (cp->pool->peek(expert, &row) != fnx::l3::OK || !row) return nullptr;
    if (bytes) *bytes = cp->geo.gs + cp->geo.ds;   // the pool's row IS this card's slice, at the width the arena sized
    return row;
}

// keep = true, the same give-back a peek() asks for: the bytes are the file's, and a seat fill must never hand the
// pool a reason to evict a row the decode is living on.
void pool_row_put_back(void* ctx, int layer, int expert, int card, const char* row) {
    if (!row) return;
    if (ColdPool* cp = seat_pool(ctx, layer, card)) cp->pool->release(expert, true);
}

// One bounded seat fill, from the one place that knows how to log it. `heat` is the caller's ranking (higher first,
// 0 = "not wanted"), or null for the arena's own entry order -- what a run with no statistics has always filled in.
long long fill_empty_seats(Model& m, const unsigned long long* heat, int max_rows, long long max_bytes,
                           const char* who) {
    if (max_rows <= 0 || max_bytes <= 0) return 0;
    if (!banks::enabled()) return 0;
    if (!banks::seat_fill_on()) return 0;
    if (banks_lease.load(std::memory_order_acquire) > 0) return 0;

    banks::SeatSupply supply;
    supply.acquire = &pool_row_for_seat;
    supply.release = &pool_row_put_back;
    supply.ctx = &m;
    std::string why;
    const long long landed = banks::fill_seats(m, heat, max_rows, max_bytes, &supply, why);

    // A seat fill runs at a standstill and lands a bounded handful, so a long run says something every so often
    // rather than every boundary; a reason it landed NOTHING is said once, like every other off-message here.
    static const long long kSeatFillLogRows = 64;
    static long long landed_total = 0, said_at = 0;
    static std::map<std::string, bool> said_why;
    if (landed <= 0) {
        if (who && *who && !why.empty() && !said_why[why]) {
            said_why[why] = true;
            std::fprintf(stderr, "fnx: l2: seat fill (%s): %s%c", who, why.c_str(), 10);
        }
        return 0;
    }
    landed_total += landed;
    if (said_at == 0 || landed_total >= said_at + kSeatFillLogRows) {
        said_at = landed_total;
        // every number under its own label: the MiB here is the CALLER's cap, not a measurement of what landed
        std::fprintf(stderr, "fnx: l2: seat fill (%s): %lld rows landed in arena seats that owned nobody, inside this "
                             "call's %.1f MiB cap (%lld rows so far; %lld rows still answering from L3, "
                             "FNX_L2_SEAT_FILL=0 for none of it)\n",
                     who, landed, (double) (max_bytes / (double) MIB), landed_total, banks::rows_out());
    }
    return landed;
}

}  // namespace

Ctx& shared() {
    static Ctx c;
    return c;
}

const Ctx& ctx() { return shared(); }

// the tier's one table, writable (see l2_offload.hpp): the bank demotion moves rows through it at a window boundary
Ctx& ctx_mutable() { return shared(); }

// FNX_L2_DIRECT_LOAD's plan, kept next to the tier it describes so setup() and the loader read one table and not two.
// It is a process singleton for the same reason the tier is: the loader runs on its own thread and setup() runs after
// every card has finished, and both need the answer to "which expert lives on the tier" before either has filled the
// tables the other would read.
PrePlan& preplan_mutable() {
    static PrePlan p;
    return p;
}

const PrePlan& preplan_ctx() { return preplan_mutable(); }

void preplan_trim_from(int first_layer, const char* why) {
    PrePlan& pp = preplan_mutable();
    if (!pp.ok || first_layer < 0 || (size_t) first_layer >= (size_t) NL) return;
    size_t back_bytes = 0;
    int gone = 0;
    for (int l = first_layer; l < NL; ++l)
        for (int e = 0; e < NEXP; ++e) {
            const size_t i = (size_t) l * NEXP + e;
            if (i >= pp.dir.size() || !pp.dir[i]) continue;
            pp.dir[i] = 0;
            pp.at[i] = -1;
            ++gone;
            if (i / (size_t) NEXP < pp.need_l.size()) back_bytes += pp.need_l[i / (size_t) NEXP];
        }
    if (!gone) return;
    pp.experts -= gone;
    pp.direct_experts = pp.experts;
    pp.used -= pp.used > back_bytes ? back_bytes : pp.used;
    pp.direct_bytes = pp.used;
    pp.skipped += gone;
    pp.why = why;
    if (!pp.experts) pp.ok = false;
}

// ---------------------------------------------------------------------------
// M3-3 (docs/m3_plan.md sec.9.12), behind FNX_L2_2Q: the arena stops being re-laid only at pass boundaries and
// trades between decode rounds instead. l2_q2_core.hpp decides which pairs are worth trading; everything below
// moves the bytes. Nothing here runs inside a decode round. arm() takes a spare stream, a number of stage frames
// on the tier and the same number of page-locked rows per card; note_tier / note_miss hand over box arrays the
// workers have already read; and boundary() - called where the previous window's streams have been synchronized
// and the cards, the tier's worker and the host workers all stand still - is the only place a row moves.
//
// The two halves, and why neither can race:
//   phase A (stage)  reads host RAM and the arena and writes only a stage frame and a page-locked row, on its own
//                    non-blocking stream, while the next round runs. Nothing live is written, so no card, no tier
//                    worker and no host worker can see a byte before phase B.
//   phase B (commit) waits for nothing. It asks whether the staged bytes landed, and if the cards are still
//                    answering it defers the whole trade to the next boundary. Only once everything has landed, at
//                    a boundary, does it write the arena row, the card's four tables, the tier's own two tables and
//                    - last, as relayout() does - both pick maps.
//
// Nothing is ever freed. A trade hands the newcomer's page-locked row to the victim and takes the victim's arena
// seat, so the bytes setup() budgeted stay exactly that size in RAM and in the arena, and a row some captured
// graph still points at cannot become dangling. FNX_L2_2Q_VERIFY folds the bytes on both ends of every move and
// stops the policy for the rest of the run the moment one byte disagrees: a silent corruption is not allowed to
// be cheaper than an honest stop.
// ---------------------------------------------------------------------------
namespace q2 {

namespace {

constexpr int kMaxFrames = 16;         // what FNX_L2_2Q_K clamps to, and what arm() reserves
constexpr long long kReportEvery = 200;   // boundaries between the diagnostic lines, so a long run says something

// one stage frame: the newcomer's bytes as they sit on the tier between the two rounds they are crossing
struct Frame {
    cudaEvent_t ev = nullptr;
    char* dev = nullptr;
};

// one page-locked row on one card. While it holds a staged victim it belongs to phase A; once a trade commits it
// becomes that victim's home in RAM, and the row the newcomer came out of takes its place in the free list.
struct Land {
    char* raw = nullptr;      // the host's name for it
    char* cdev = nullptr;     // the card's name for the same bytes, taken in arm() while standing on that card
    size_t cap = 0;
    int cls = -1;             // the shape it currently fits (-1: any)
};

// how one expert of a layer is laid out on every card and in the arena. Same four numbers relay_picks() derives,
// so the two paths cannot drift apart.
struct Lay {
    bool ok = false;
    size_t need = 0;
    size_t pre[(size_t) NCARD] = {};
    size_t gs[(size_t) NCARD] = {};
    size_t ds[(size_t) NCARD] = {};
};

// a staged pair, from the round that staged it to the boundary that commits it. The core's own Pair carries the
// ranking; this is the CUDA side of the same trade.
struct Pend {
    int ni = 0, vi = 0;
    int cls = 0;
    int frame = -1;
    // No landing row on any card yet. The brace list this replaces named only the first two cards, so a fresh
    // pair on a three-card build started out holding row 0 of card 2 and handed it back a second time.
    int land[(size_t) NCARD];
    long long row = -1;
    Pend() { for (size_t i = 0; i < (size_t) NCARD; ++i) land[i] = -1; }
};

struct Stats {
    long long rounds = 0, staged = 0, committed = 0, deferred = 0, verify_bad = 0;
    // Why a proposal did not turn into a trade, counted apart. One shared no_land could not tell a tier that was
    // simply full (no_frame: k frames, delay 1, so at most k over two rounds - the ceiling the run measured as
    // 3.4-4.1 pairs a round) from rows that went short (no_land), an expert the host could not describe (no_piece)
    // or a copy that failed (no_post). no_land=1451 was the first of these, plus rows stranded by the old rule.
    long long no_land = 0, no_frame = 0, no_piece = 0, no_post = 0;
    double us_sum = 0, us_max = 0;      // the publishing path alone: what a run without the verify knob would cost
    double vus_sum = 0, vus_max = 0;    // the FNX_L2_2Q_VERIFY folds, timed apart so the line above stays honest
    // The table guard, which runs with the checking knob off: entries it put a row back into, and entries whose row
    // nobody could name (reported, never invented). Both are the same fault seen from either side - a first-tier
    // slot that names no bytes is the address a 2080 Ti faults on - so they travel on the periodic line.
    // wrongpair counts the entries whose two halves name live bytes that are not the pair they should: a seat
    // somebody else holds, or a copy that outlived the slot. The guard counts those and writes nothing, because
    // deciding who owns a seat is the tier's job - but 2,142 tokens of prefill is what they cost when it is wrong.
    long long healed = 0, unnameable = 0, wrongpair = 0;
};

struct St {
    std::atomic<bool> ready{false};   // the one branch the decode path pays for; set last by arm()
    bool off_forever = false;
    bool prefill = false;
    bool do_verify = false;
    // Whether a trade waits for the cards to stand still before it moves a page-locked row. The two waits at
    // the head of commit() count the tier's and the host workers' own queues; neither knows that a card is
    // still inside a window's deferred L1 copies, and this policy has no handle on a card's streams. FNX_L2_2Q_QUIESCE=0
    // takes the wait back out.
    bool do_quiesce = true;
    std::mutex mu;
    int k = 0;
    size_t frame_bytes = 0;
    size_t lmax[(size_t) NCARD] = {};
    // Every distinct expert row size a layer of this model asks a card for, smallest first, as arm() measures it
    // from the same loop it takes lmax from. land_keep() (the header) reads the smallest so a tail no layer can use
    // is not kept warm, and take_land() reads the rest so a small layer never eats the last row a bigger one holds.
    std::array<std::vector<size_t>, (size_t) NCARD> shapes{};
    // cls_need[shape][card]: the exact number of bytes one expert of that shape occupies on that card. A row a
    // committed trade hands back is sized for the shape it came from; audit_tables() checks it against this.
    std::vector<std::vector<size_t>> cls_need;
    // FNX_L2_2Q_VERIFY only. The five tables a card reads for every expert, mirrored into page-locked scratch, and
    // the rules each entry was already breaking when arm() first looked - the model's own arrangement, exempted from
    // then on so a checking run does not stop the policy over a layout it did not make.
    char* audit_pin[(size_t) NCARD] = {};
    std::vector<std::vector<unsigned char>> audit_base;
    int audit_said = 0;                 // a few lines at most: a broken table must not flood the log
    // The table guard, which runs with the checking knob off because the fault it prevents is an illegal access on
    // a card rather than a diagnostic. guard_pin mirrors a card's gate|up table, its down table and its slot
    // table; guard_base remembers the entries that already named no row when arm() first looked - the model's own
    // arrangement, exempted exactly as the audit exempts it. live_pin holds the two slot numbers of every trade,
    // read off the card itself: g.slot[] is a boundary-old mirror, and a card moves slots in mid-window
    // (cache_plan, moe.cuh:155-157), so a commit may not publish "this expert follows the page-locked row" alone.
    char* guard_pin[(size_t) NCARD] = {};
    std::vector<std::vector<unsigned char>> guard_base;
    int* live_pin[(size_t) NCARD] = {};
    size_t guard_n = 0;                 // entries a card's guard mirror has room for
    int live_cap = 0;                   // trades a card's live-slot read covers in one pass
    bool do_heal = false, do_live = false;
    int heal_said = 0;                  // a few lines at most, like the audit's
    cudaStream_t cs = nullptr;                  // the tier's spare stream: phase A and the arena write
    cudaStream_t gst[(size_t) NCARD] = {};      // one per card, only for the four tables of a committed trade
    const char** ptab[(size_t) NCARD] = {};     // page-locked scratch for those tables
    std::vector<Frame> fr;
    std::vector<int> free_fr;
    std::vector<unsigned char> fr_used;                 // is this frame borrowed? the free list's double-check
    std::vector<std::vector<Land>> land;
    std::vector<std::vector<int>> free_land;
    std::vector<std::vector<unsigned char>> land_used;  // the same check for a card's page-locked rows
    std::vector<Pend> pend;
    std::vector<unsigned char> l1;              // [NL * NEXP]: a card's own slot holds this expert
    std::vector<std::vector<int>> slot;         // the live slot tables phase A read
    std::vector<int> scan;                      // the entries that hold an arena seat right now
    size_t scan_n = 0;
    std::vector<int> cls;                       // [NL * NEXP]: the shape group, -1 trades in neither direction
    std::vector<Lay> lay;
    Seg* dseg = nullptr;                        // phase-A scratch for FNX_L2_2Q_VERIFY only
    unsigned long long* dfold = nullptr;
    int fold_cap = 0;                           // how many fold requests that scratch holds (VERIFY only)
    int seg_cap = kFoldSegCap;                  // and how many segments each of those requests may carry
    Stats diag;
    long long round = 0;
    Core core;
    Feed feed_tier, feed_host;
};

St& qs() {
    // never given back: the closing line prints from a static destructor, and by then the numbers it prints and the
    // lock that guards them have to still exist. A few hundred bytes at process end is the honest price for that.
    static St* s = new St();
    return *s;
}

void turn_off(St& g, const char* reason) {
    g.ready.store(false, std::memory_order_seq_cst);
    g.off_forever = true;
    std::fprintf(stderr, "fnx: l2: 2q: off: %s%c", reason, 10);
}

void report(St& g, const char* tail) {
    const double avg = g.diag.committed > 0 ? g.diag.us_sum / (double) g.diag.committed : 0.0;
    const double vavg = g.diag.committed > 0 ? g.diag.vus_sum / (double) g.diag.committed : 0.0;
    // Only when there is something to say: the line an operator greps for has to keep its shape on a healthy run.
    char wrong[48];
    wrong[0] = 0;
    if (g.diag.wrongpair) std::snprintf(wrong, sizeof(wrong), " wrongpair=%lld", g.diag.wrongpair);
    std::fprintf(stderr,
                 "fnx: l2: 2q: rounds=%lld staged=%lld committed=%lld deferred=%lld no_land=%lld no_frame=%lld "
                 "no_piece=%lld no_post=%lld bad=%lld healed=%lld unnameable=%lld%s commit_us=%.0f/%.0f "
                 "verify_us=%.0f/%.0f verify=%s%s%s\n",
                 g.diag.rounds, g.diag.staged, g.diag.committed, g.diag.deferred, g.diag.no_land, g.diag.no_frame,
                 g.diag.no_piece, g.diag.no_post, g.diag.verify_bad, g.diag.healed, g.diag.unnameable, wrong, avg,
                 g.diag.us_max, vavg, g.diag.vus_max,
                 g.do_verify ? "on" : "off", tail ? " " : "", tail ? tail : "");
}

// The five tables one card reads for every expert, mirrored into page-locked scratch. Read the way commit()'s step
// (3) reads them - the card's own stream, waited once, standing in that card's context - so the audit sees the same
// settled state the policy publishes from. This is FNX_L2_2Q_VERIFY's long check, so it is allowed to wait.
// About 0.9 MiB a card, read once every kReportEvery rounds.
bool audit_read(Model& m, St& g, int t) {
    const CardW& cw = m.cards[(size_t) t];
    const size_t nidx = (size_t) NL * NEXP;
    if (!cw.ec.ep_gu || !cw.ec.ep_dn || !cw.ec.host_gu || !cw.ec.host_dn || !cw.ec.slot_of) return false;
    if (!g.audit_pin[(size_t) t] || !g.gst[(size_t) t]) return false;
    OnDevice on_card(cw.dev);
    if (!on_card.ok) return false;
    const size_t per = nidx * sizeof(char*);
    char* pin = g.audit_pin[(size_t) t];
    const void* src[(size_t) 5] = {cw.ec.ep_gu, cw.ec.ep_dn, cw.ec.host_gu, cw.ec.host_dn, cw.ec.slot_of};
    const size_t len[(size_t) 5] = {per, per, per, per, nidx * sizeof(int)};
    size_t off = 0;
    for (int w = 0; w < 5; ++w) {
        if (cudaMemcpyAsync(pin + off, src[w], len[w], cudaMemcpyDeviceToHost, g.gst[(size_t) t]) != cudaSuccess)
            return false;
        off += len[w];
    }
    if (cudaStreamSynchronize(g.gst[(size_t) t]) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

// What a card's tables claim, checked against the placement and against the ledger - all NL * NEXP entries of it,
// not just the two experts this round's trade touched, because the fault a long run hit was an address nobody could
// account for rather than a byte that disagreed. Four rules the tables have to satisfy:
//
//   nullpair  gate|up and down are one pair: one table may not name a place while the other names nothing.
//   slotptr   an expert that holds a first-tier slot is read out of that slot, and a slot number counts over every
//             pool at once: the table may only hold pool[p] + (slot - s0[p]) * slot_bytes[p], the one row that slot
//             owns. An address merely somewhere inside the pool is a different expert's slot.
//   dnoff     the down slice begins dn_off after the gate|up slice - in a pool and in a page-locked row alike.
//   homeless  the bytes a reader reaches have to be somewhere: a slot, an arena seat, or a page-locked row.
//
// plus the ledger's own shape: one entry per address, a free list of the entries that are really spare, and a size
// a layer of this model could actually have asked for.
//
// A rule already broken when arm() looked is remembered and exempted for the rest of the run: that is the model's
// own arrangement, not this policy's doing, and a knob that cried wolf at startup only gets switched off. Anything
// new is one line, counted in the periodic report, and stops the policy - an address nobody can explain is the kind
// that faults on the card a thousand rounds later. baseline is that first look: it records the exemptions and fails
// nothing.
void audit_tables(Model& m, Ctx& c, St& g, bool baseline) {
    const size_t nidx = (size_t) NL * NEXP;
    if (g.audit_base.size() < (size_t) NCARD) g.audit_base.resize((size_t) NCARD);
    long long fresh = 0;
    for (int t = 0; t < NCARD; ++t) {
        const auto tcard = std::chrono::steady_clock::now();
        const CardW& cw = m.cards[(size_t) t];
        if (g.audit_base[(size_t) t].size() != nidx) g.audit_base[(size_t) t].assign(nidx, 0);
        if (!audit_read(m, g, t)) {
            std::fprintf(stderr, "fnx: l2: 2q: audit: card %d has no expert tables to audit%c", t, 10);
            continue;
        }
        if (g.land.size() < (size_t) NCARD) continue;
        const size_t per = nidx * sizeof(char*);
        const char* pin = g.audit_pin[(size_t) t];
        const char* const* gu = (const char* const*) (pin + 0 * per);
        const char* const* dn = (const char* const*) (pin + 1 * per);
        const char* const* hgu = (const char* const*) (pin + 2 * per);
        const char* const* hdn = (const char* const*) (pin + 3 * per);
        const int* slot = (const int*) (pin + 4 * per);
        size_t exempt = 0;
        long long newbad = 0;
        for (size_t i = 0; i < nidx; ++i) {
            const int l = (int) (i / (size_t) NEXP);
            const int p = cw.ec.pool_of[l];
            const bool pool_ok = p >= 0 && p < EC_POOLS && cw.ec.pool[p] && cw.ec.slot_bytes[p] > 0;
            unsigned char mask = 0;
            if ((gu[i] == nullptr) != (dn[i] == nullptr)) mask |= 1;
            if ((hgu[i] == nullptr) != (hdn[i] == nullptr)) mask |= 2;
            if (slot[i] >= 0) {
                if (!pool_ok) mask |= 4;
                else {
                    const char* base = cw.ec.pool[p];
                    const size_t sb = cw.ec.slot_bytes[p];
                    // pool[p] is one array per pool, so its valid slots are [s0[p], s0[p] + n[p]) and the row of a
                    // slot starts (slot - s0[p]) * sb into it - what the swap kernels do (kernels.cu:1868) and what
                    // the tables therefore have to say. The old test asked only that the address be inside the pool
                    // at a slot boundary, which counted the model's own arrangement as broken.
                    const int first = cw.ec.s0[p];
                    if (slot[i] < first || slot[i] >= first + cw.ec.n[p]) mask |= 4;
                    else if (gu[i] != base + (size_t) (slot[i] - first) * sb) mask |= 4;
                }
            }
            if (pool_ok && gu[i] && dn[i] != gu[i] + cw.ec.dn_off[p]) mask |= 8;
            if (slot[i] < 0 && (size_t) i < c.at.size() && c.at[i] < 0 && !hgu[i]) mask |= 16;
            if (baseline) {
                g.audit_base[(size_t) t][i] = mask;
                if (mask) ++exempt;
                continue;
            }
            mask &= (unsigned char) ~g.audit_base[(size_t) t][i];
            if (!mask) continue;
            ++newbad;
            if (g.audit_said < 6) {
                ++g.audit_said;
                std::fprintf(stderr, "fnx: l2: 2q: audit: card %d layer %d expert %d slot %d rules=%d%c", t, l,
                             (int) (i % (size_t) NEXP), slot[i], (int) mask, 10);
            }
        }
        // The ledger: one entry per address, no two entries claiming part of one row, a free list that says exactly
        // what is spare, and no entry sized for a shape this model never asked for.
        const auto& v = g.land[(size_t) t];
        std::vector<std::pair<unsigned long long, size_t>> span;
        span.reserve(v.size());
        std::vector<unsigned char> onlist(v.size(), 0);
        size_t rows_free = 0, bad_size = 0, bad_free = 0, dup_free = 0, unlisted = 0;
        double cap_all = 0.0;
        for (size_t i = 0; i < v.size(); ++i) {
            if (!v[i].raw || !v[i].cdev || v[i].cap == 0) ++bad_size;
            else {
                if (v[i].cls >= 0 && (size_t) v[i].cls < g.cls_need.size() &&
                    v[i].cap != g.cls_need[(size_t) v[i].cls][(size_t) t]) ++bad_size;
                span.push_back({(unsigned long long) v[i].raw, v[i].cap});
                cap_all += (double) v[i].cap;
            }
            if (g.land_used[(size_t) t][i] == 0) ++rows_free;
        }
        for (size_t j = 0; j < g.free_land[(size_t) t].size(); ++j) {
            const int i = g.free_land[(size_t) t][j];
            if (i < 0 || (size_t) i >= v.size() || g.land_used[(size_t) t][(size_t) i]) ++bad_free;
            else if (onlist[(size_t) i]++) ++dup_free;
        }
        for (size_t i = 0; i < v.size(); ++i)
            if (g.land_used[(size_t) t][i] == 0 && !onlist[(size_t) i]) ++unlisted;
        std::sort(span.begin(), span.end());
        size_t overlap = 0;
        for (size_t i = 1; i < span.size(); ++i)
            if (span[i].first < span[i - 1].first + span[i - 1].second) ++overlap;
        const double audit_us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - tcard).count();
        std::fprintf(stderr,
                     "fnx: l2: 2q: audit: card %d entries=%zu free=%zu bytes=%.1f MiB overlap=%zu bad_size=%zu "
                     "free_list_bad=%zu exempt=%zu new_bad=%lld audit_us=%.0f%s\n",
                     t, v.size(), rows_free, cap_all / 1048576.0, overlap, bad_size, bad_free + dup_free + unlisted,
                     exempt, newbad, audit_us, baseline ? " (at arm)" : "");
        if (!baseline) fresh += newbad + (long long) (overlap + bad_size + bad_free + dup_free + unlisted);
    }
    // One counted fault per audit, not one per card: the periodic line's bad= has to stay 0 while nothing is wrong,
    // and an address nobody can explain is the kind that turns into an illegal access a thousand rounds later.
    if (!baseline && fresh > 0) {
        ++g.diag.verify_bad;
        turn_off(g, "an audit of the tables a card reads found a pointer it cannot explain");
    }
}

// The guard the run pays for with the checking knob OFF. A slot number and a row pointer are ONE pair: a card keeps
// the job of an expert whose slot_of entry is >= 0 (moe.cuh:364) and reads it through w.ep[e] with no null check at
// all (moe_w.cuh:9), so a slot that names no bytes is a warp faulting on page zero - on 2080 Ti that is Xid 13
// "Out Of Range Address", and it surfaces as "sfnx: failed: window sync: an illegal memory access".
//
// The pair moves on both sides at once: the card promotes and demotes mid-window (k_dmz_commit, kernels.cu:1959-1963
// and k_dmz_commit_tail, kernels.cu:2025-2029; cache_plan's own demote, moe.cuh:156-157), while commit() step (3)
// publishes "this expert now follows the page-locked row" from g.slot[], a mirror of the slot table read at the head
// of the boundary. When the card moved a slot in between, that mirror is the only authority the publish reads, and
// it can name an expert a slot while writing nulls over the row it owns.
//
// So this pass asks each entry the one question the desk test drives (l2_table_guard.hpp) and repairs the missing
// half from the slot the card itself reported: pool[p] + (slot - s0[p]) * slot_bytes[p], with the down slice
// dn_off[p] after it - the same row the swap kernels derive. An entry whose row nobody can name is counted and left
// exactly as it is: inventing an address is how a wrong one becomes a fault a thousand rounds later. baseline is
// arm()'s first look, which records the model's own arrangement as exempt and writes nothing.
//
// And the question a null test cannot ask: is the NON-null address this entry holds still bytes anybody owns? A
// first-tier slot with an address inside a page-locked block that was given back (drop_host frees the block two
// lines after it publishes the tables) names a place just as loudly as a live row does, and both cards read the
// same UVA because those blocks are Mapped | Portable - which is why a 2080 Ti of one card and a 2080 Ti of the
// other fault with the same Out Of Range Address in the same second. So this pass mirrors the two host tables as
// well, asks heal_slot_row_pair with the ranges this card can still vouch for, and rewrites BOTH halves of a pair
// that names bytes that are gone.
void heal_slot_tables(Model& m, St& g, bool baseline) {
    const size_t nidx = (size_t) NL * NEXP;
    if (g.guard_n < nidx || g.guard_base.size() < (size_t) NCARD) return;
    const Ctx& c = shared();
    const size_t per = nidx * sizeof(char*);
    for (int t = 0; t < NCARD; ++t) {
        const CardW& cw = m.cards[(size_t) t];
        char* pin = g.guard_pin[(size_t) t];
        if (!pin || !cw.ec.ep_gu || !cw.ec.ep_dn || !cw.ec.slot_of || !cw.ec.host_gu || !cw.ec.host_dn) continue;
        if (g.guard_base[(size_t) t].size() != nidx) g.guard_base[(size_t) t].assign(nidx, 0);
        OnDevice on_card(cw.dev);
        if (!on_card.ok) continue;
        // Five tables, laid out the way the checking knob mirrors them (audit_read): the two the card reads in
        // place, the two host addresses they are paired with, and the slot table that is the authority on both.
        char* gu_tab = pin;
        char* dn_tab = pin + per;
        char* hgu_tab = pin + 2 * per;
        char* hdn_tab = pin + 3 * per;
        int* slot_tab = (int*) (pin + 4 * per);
        const void* src[(size_t) 5] = {cw.ec.ep_gu, cw.ec.ep_dn, cw.ec.host_gu, cw.ec.host_dn, cw.ec.slot_of};
        const size_t len[(size_t) 5] = {per, per, per, per, nidx * sizeof(int)};
        bool read_ok = true;
        size_t off = 0;
        for (int w = 0; w < 5 && read_ok; ++w) {
            read_ok = cudaMemcpy(pin + off, src[w], len[w], cudaMemcpyDeviceToHost) == cudaSuccess;
            off += len[w];
        }
        if (!read_ok) {
            (void) cudaGetLastError();
            continue;
        }
        // Which bytes this card may still be handed as an address. Its pools (the seats themselves), the page-locked
        // rows the policy reserved for a staged victim, the smaller blocks drop_host laid down, and one span over
        // every address this card's own host tables name - the page-locked originals never wrote their bounds down
        // anywhere else, and their UVA is what a table legitimately points at. That last one is drawn wide on
        // purpose, which is also why it cannot be the whole answer: the block a drop handed back lies between the
        // lowest and the highest address these same tables still name, so the ranges drop_host recorded as freed
        // have to outrank it or the proof that an alias is dead is swallowed by its own span. A card whose list
        // runs out fails open: the guard keeps the null test it always had and rewrites nothing it cannot prove dead.
        ReadRanges live;
        for (int p = 0; p < EC_POOLS; ++p)
            if (cw.ec.pool[p] && cw.ec.n[p] > 0 && cw.ec.slot_bytes[p] > 0)
                live.add(cw.ec.pool[p], (size_t) cw.ec.n[p] * cw.ec.slot_bytes[p]);
        for (size_t q = 0; q < g.land[(size_t) t].size(); ++q)
            live.add(g.land[(size_t) t][q].cdev, g.land[(size_t) t][q].cap);
        for (size_t q = 0; q < c.freed_spans.size(); ++q)
            live.add_dead(c.freed_spans[q].base, c.freed_spans[q].bytes);
        for (int l = 0; l < NL; ++l) {
            const size_t k = (size_t) t * (size_t) NL + (size_t) l;
            if (k < c.new_host.size())
                live.add(c.new_host[k], k < c.new_host_bytes.size() ? c.new_host_bytes[k] : (size_t) 0);
        }
        // The five tables, in the shape the loop below reads them. Declared before the coarse span is drawn,
        // because that span is drawn from what the host tables name.
        char** gu = (char**) gu_tab;
        char** dn = (char**) dn_tab;
        const char* const* hgu = (const char* const*) hgu_tab;
        const char* const* hdn = (const char* const*) hdn_tab;
        {
            const char* lo = nullptr;
            const char* hi = nullptr;
            for (size_t i = 0; i < nidx; ++i)
                for (int w = 0; w < 2; ++w) {
                    const char* v = w ? hdn[i] : hgu[i];
                    if (!v) continue;
                    if (!lo || v < lo) lo = v;
                    if (!hi || v > hi) hi = v;
                }
            if (lo && hi) live.add_coarse(lo, (size_t) (hi - lo) + 1);
        }
        std::vector<unsigned char> fix_gu(nidx, 0), fix_dn(nidx, 0);
        long long healed = 0, unnameable = 0, wrongpair = 0;
        for (size_t i = 0; i < nidx; ++i) {
            const int p = cw.ec.pool_of[i / (size_t) NEXP];
            PoolRows pr;
            if (p >= 0 && p < EC_POOLS) {
                pr.base = cw.ec.pool[p];
                pr.first = cw.ec.s0[p];
                pr.count = cw.ec.n[p];
                pr.row_bytes = cw.ec.slot_bytes[p];
                pr.dn_at = cw.ec.dn_off[p];
            }
            const char* wg = gu[i];
            const char* wd = dn[i];
            const int r = heal_slot_row_pair<const char*, ReadRanges>(pr, live, (long long) slot_tab[i], gu[i], dn[i],
                                                                     hgu[i], hdn[i], &wg, &wd);
            if (baseline) {
                // The model's own arrangement, exempt from here on - with one exception. "An address inside bytes
                // that are gone" is exempted by nothing, whenever it was written: drop_host runs before arm() does,
                // so the stale alias a drop leaves behind would otherwise be recorded as the layout this run has to
                // live with, and the next prefill would be the one to answer for it.
                if (r != 0 && r != 4) g.guard_base[(size_t) t][i] = 1;
                continue;
            }
            if (g.guard_base[(size_t) t][i]) continue;
            if (r == -2) {
                ++wrongpair;
                continue;
            }
            if (r < 0) {
                ++unnameable;
                continue;
            }
            // A row that already names its own bytes has nothing to say. This is the state a healthy table stays
            // in, and the reason a quiet run still reports healed=0 rather than the size of its tables.
            if (r == 0) continue;
            if (r == 4) {
                // Neither half is the pair this entry should name and at least one half is gone: put the whole pair
                // back, never one half of it. A surviving stale half is the address a warp faults on, and a row
                // split between two allocations is a wrong answer rather than a repair.
                gu[i] = (char*) wg;
                dn[i] = (char*) wd;
                fix_gu[i] = 1;
                fix_dn[i] = 1;
            } else {
                if (r & 1) {
                    gu[i] = (char*) wg;
                    fix_gu[i] = 1;
                }
                if (r & 2) {
                    dn[i] = (char*) wd;
                    fix_dn[i] = 1;
                }
            }
            ++healed;
            if (g.heal_said < 6) {
                ++g.heal_said;
                std::fprintf(stderr, "fnx: l2: 2q: heal: card %d layer %d expert %d slot %d halves=%d%c", t,
                             (int) (i / (size_t) NEXP), (int) (i % (size_t) NEXP), slot_tab[i], (int) r, 10);
            }
        }
        if (baseline) continue;
        // Up again: only the halves that were found missing, and only in the runs they were found in. A table with
        // nothing wrong costs no write at all, which is the state every healthy run stays in.
        const unsigned char* flags[2] = {fix_gu.data(), fix_dn.data()};
        const char* src2[2] = {gu_tab, dn_tab};
        char* dst[2] = {(char*) (void*) cw.ec.ep_gu, (char*) (void*) cw.ec.ep_dn};
        for (int w = 0; w < 2; ++w) {
            for (size_t i = 0; i < nidx;) {
                if (!flags[w][i]) {
                    ++i;
                    continue;
                }
                size_t j = i + 1;
                while (j < nidx && flags[w][j]) ++j;
                const size_t off2 = i * sizeof(char*);
                if (cudaMemcpy(dst[w] + off2, src2[w] + off2, (j - i) * sizeof(char*),
                               cudaMemcpyHostToDevice) != cudaSuccess) {
                    (void) cudaGetLastError();
                    break;
                }
                i = j;
            }
        }
        g.diag.healed += healed;
        g.diag.unnameable += unnameable;
        g.diag.wrongpair += wrongpair;
    }
}

// Fold a whole batch on the card: zero every result pair, put every segment list up, launch the tier's own kernel
// once per request, then wait for the lot exactly once. Doing it a trade at a time - which is what this did first -
// costs four blocking calls per trade, and a checking run paid 70 ms for it. FNX_L2_2Q_VERIFY only, and the caller
// stands in the tier's context.
bool arena_fold_batch(St& g, const std::vector<FoldReq>& req, std::vector<unsigned long long>& out) {
    const int n = (int) req.size();
    out.assign((size_t) n * 2, 0ull);
    if (n == 0) return true;
    if (n > g.fold_cap) return false;
    if (cudaMemsetAsync(g.dfold, 0, (size_t) n * 2 * sizeof(unsigned long long), g.cs) != cudaSuccess) return false;
    for (int j = 0; j < n; ++j) {
        Seg* at = g.dseg + (size_t) j * (size_t) g.seg_cap;
        if (cudaMemcpyAsync(at, req[(size_t) j].segs, (size_t) req[(size_t) j].nseg * sizeof(Seg),
                            cudaMemcpyHostToDevice, g.cs) != cudaSuccess)
            return false;
        k_fold_one<<<1024, 256, 0, g.cs>>>(req[(size_t) j].dev, at, req[(size_t) j].nseg, g.dfold + 2 * j);
        if (cudaGetLastError() != cudaSuccess) return false;
    }
    if (cudaStreamSynchronize(g.cs) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (cudaMemcpy(out.data(), g.dfold, (size_t) n * 2 * sizeof(unsigned long long), cudaMemcpyDeviceToHost) !=
        cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

void release_pair(St& g, const Pend& pe) {
    give_frame(g, pe.frame);
    for (int t = 0; t < NCARD; ++t) give_land(g, t, pe.land[(size_t) t]);
}

// The ledger - take_frame / give_frame / take_land / give_land / hand_back_land / trim_land / land_keep /
// land_owner / land_clash / find_pend / settle_pend / lay_row - lives in l2_q2_core.hpp, so the host-only check
// drives exactly the rules the cards run.

// the newcomer's host rows for one card, in the order the arena holds them. The same rule drop_host() and
// relay_picks() use, so the bytes phase A reads are the bytes the arena row is meant to hold.
bool host_pieces(const CardW& cw, int i, const Lay& ly, int t, std::vector<Piece>& out) {
    out.clear();
    if (i < 0) return false;
    if ((size_t) i >= cw.cpu_host_gu.size() || (size_t) i >= cw.cpu_host_dn.size()) return false;
    const char* g = cw.cpu_host_gu[(size_t) i];
    const char* d = cw.cpu_host_dn[(size_t) i];
    const size_t gs = ly.gs[(size_t) t], ds = ly.ds[(size_t) t];
    if (!g || !d) return false;
    if (d == g + gs) out.push_back({g, gs + ds});
    else {
        out.push_back({g, gs});
        out.push_back({d, ds});
    }
    return !out.empty();
}

// The live first-tier slots, both cards. A trade may not touch an expert a card is answering from its own slot:
// that byte belongs to the card, not to this tier, and sec.9.9's rule about a victim that keeps its slot only
// makes sense if the slot did not move underneath it. Read the way relay_picks() reads it.
bool read_slots(Model& m, St& g, const char** reason) {
    const size_t nidx = (size_t) NL * NEXP;
    for (int t = 0; t < NCARD; ++t) {
        const CardW& cw = m.cards[(size_t) t];
        if (!cw.ec.slot_of) {
            *reason = "a card's first-tier slot table is not readable";
            return false;
        }
        std::vector<int>& sl = g.slot[(size_t) t];
        sl.assign(nidx, -1);
        OnDevice on_card(cw.dev);
        if (!on_card.ok ||
            cudaMemcpy(sl.data(), cw.ec.slot_of, nidx * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) {
            *reason = "a card's first-tier slot table would not come down";
            return false;
        }
    }
    for (size_t i = 0; i < nidx; ++i) {
        unsigned char veto = 0;
        for (int t = 0; t < NCARD; ++t)
            if (g.slot[(size_t) t][i] >= 0) veto = 1;
        g.l1[i] = veto;
    }
    return true;
}

// Reserve what the policy needs and let it start. One stream on the tier, one per card for the tables a committed
// trade publishes, k stage frames on the tier and k page-locked rows per card. Nothing is ever freed: a trade hands
// a frame's bytes into the arena and a row to the expert that becomes its owner, so no name a captured graph holds
// can outlive the bytes it names. Any failure leaves the policy off with one line and the placement exactly as
// setup() left it, which is the same outcome an unset knob has.
void do_arm(Model& m) {
    St& g = qs();
    std::lock_guard<std::mutex> lock(g.mu);
    if (g.ready.load(std::memory_order_seq_cst) || g.off_forever) return;
    Ctx& c = shared();
    const size_t nidx = (size_t) NL * NEXP;
    bool bad = false;
    const char* why = "";
    auto bail = [&](const char* w) { bad = true; why = w; };

    if (!c.ok || !c.arena || c.at.size() != nidx) bail("the arena is not in place, so there is no seat to trade into");
    if (c.dev < 0) bail("the tier has no device of its own to stage on");
    for (int t = 0; t < NCARD && !bad; ++t) {
        if (!dec::map(t)) bail("a card has no pick map for the policy to keep current");
        if (!m.cards[(size_t) t].ec.slot_of) bail("a card has no first-tier slot table for the policy to read");
    }

    // how one expert of each layer is laid out, on every card and in the arena. The same four numbers relay_picks()
    // derives, in the same order, so the two paths cannot drift apart: the pool's row and the host row's strides must
    // agree, and the arena row must be the cards' slices packed in card order the way setup() filled it.
    g.lay.assign((size_t) NL, Lay());
    g.cls.assign(nidx, -1);
    std::map<std::vector<unsigned long long>, int> group;
    for (int l = 0; l < NL && !bad; ++l) {
        Lay ly;
        bool unfit = false;
        for (int t = 0; t < NCARD; ++t) {
            const CardW& cw = m.cards[(size_t) t];
            const int p = cw.ec.pool_of[l];
            const size_t gs = cw.L[(size_t) l].gu_e_stride, ds = cw.L[(size_t) l].down_e_stride;
            if (p < 0 || p >= EC_POOLS || gs == 0 || ds == 0 || cw.ec.dn_off[p] != gs || cw.ec.slot_bytes[p] != gs + ds) {
                unfit = true;
                break;
            }
            ly.gs[(size_t) t] = gs;
            ly.ds[(size_t) t] = ds;
        }
        if (unfit) continue;
        // the arena row's payload and each card's place inside it, with no padding between the slices
        if (!lay_row(ly, NCARD)) continue;
        // the same rule the dry-run uses: two layers may trade only if every one of these numbers matches, so a row
        // always lands on a row that holds exactly the same thing (sec.9.8). Layers that share a key share a class.
        const std::vector<unsigned long long> key = shape_key(m, l);
        if (key.empty()) continue;
        int cid = -1;
        const std::map<std::vector<unsigned long long>, int>::iterator hit = group.find(key);
        if (hit != group.end()) cid = hit->second;
        else {
            cid = (int) group.size();
            group.insert(std::make_pair(key, cid));
        }
        g.lay[(size_t) l] = ly;
        for (int e = 0; e < NEXP; ++e) g.cls[(size_t) l * (size_t) NEXP + (size_t) e] = cid;
    }

    size_t fb = 0;
    for (int l = 0; l < NL; ++l)
        if (g.lay[(size_t) l].need > fb) fb = g.lay[(size_t) l].need;
    if (fb == 0) bail("no layer of this model is described the way a one-for-one trade needs");
    // What one expert of each shape costs on each card, so the ledger can tell a row that claims the wrong number
    // of bytes from one that does not. The shape numbers came out of the loop above, in the order it made them.
    g.cls_need.assign((size_t) group.size(), std::vector<size_t>((size_t) NCARD, 0));
    for (int l = 0; l < NL; ++l) {
        const int cid = g.cls[(size_t) l * (size_t) NEXP];
        if (cid < 0 || (size_t) cid >= g.cls_need.size() || !g.lay[(size_t) l].ok) continue;
        for (int t = 0; t < NCARD; ++t)
            g.cls_need[(size_t) cid][(size_t) t] =
                g.lay[(size_t) l].gs[(size_t) t] + g.lay[(size_t) l].ds[(size_t) t];
    }
    for (int t = 0; t < NCARD && !bad; ++t) {
        size_t mx = 0;
        std::vector<size_t> sh;
        for (int l = 0; l < NL; ++l) {
            const size_t one = g.lay[(size_t) l].gs[(size_t) t] + g.lay[(size_t) l].ds[(size_t) t];
            if (one > mx) mx = one;
            if (one && std::find(sh.begin(), sh.end(), one) == sh.end()) sh.push_back(one);
        }
        g.lmax[(size_t) t] = mx;
        // Ascending, keeping the largest kMaxShapes of them. The smallest is the tail floor land_keep() holds, and
        // each shape above it is a row the ledger owes to a bigger layer (take_land(), the header). A model with
        // more layouts than that still trades; the reserve just stops covering the shapes it had to drop.
        std::sort(sh.begin(), sh.end());
        if (sh.size() > (size_t) kMaxShapes) sh.erase(sh.begin(), sh.end() - (size_t) kMaxShapes);
        g.shapes[(size_t) t] = sh;
        if (mx == 0) bail("a card has no expert row for the policy to hold in page-locked memory");
    }
    if (!bad) {
        g.k = (int) k();
        if (g.k > kMaxFrames) g.k = kMaxFrames;
        if (g.k < 1) g.k = 1;
        g.do_verify = verify() != 0;
        g.do_quiesce = env_int("FNX_L2_2Q_QUIESCE", 1) != 0;
    }

    if (!bad) {
        OnDevice on_tier(c.dev);
        if (!on_tier.ok || cudaStreamCreateWithFlags(&g.cs, cudaStreamNonBlocking) != cudaSuccess)
            bail("the tier would not give the policy a stream of its own");
        for (int t = 0; t < NCARD && !bad; ++t) {
            const CardW& cw = m.cards[(size_t) t];
            OnDevice on_card(cw.dev);
            if (!on_card.ok || cudaStreamCreateWithFlags(&g.gst[(size_t) t], cudaStreamNonBlocking) != cudaSuccess) {
                bail("a card would not give the policy a stream for the tables it owns");
                break;
            }
        }
    }

    // stage frames, on the tier. One per pair, so phase A never writes a frame another pair is still crossing.
    if (!bad) {
        OnDevice on_tier(c.dev);
        g.fr.resize((size_t) g.k);
        g.fr_used.assign((size_t) g.k, 0);
        for (int i = 0; i < g.k && !bad; ++i) {
            Frame& f = g.fr[(size_t) i];
            if (cudaMalloc((void**) &f.dev, fb) != cudaSuccess ||
                cudaEventCreateWithFlags(&f.ev, cudaEventDisableTiming) != cudaSuccess) {
                bail("the tier has no room left for the stage frames the policy asked for");
                break;
            }
            g.free_fr.push_back(i);
        }
        g.frame_bytes = fb;
        // room for a whole commit at once: two folds per card per trade before a byte moves, one per card after it.
        // Two kilobytes, and the reason a checking run stopped paying four blocking calls per trade.
        g.fold_cap = 2 * NCARD * kMaxFrames;
        g.seg_cap = kFoldSegCap;
        if (!bad && g.do_verify &&
            (cudaMalloc((void**) &g.dseg, (size_t) g.fold_cap * (size_t) g.seg_cap * sizeof(Seg)) != cudaSuccess ||
             cudaMalloc((void**) &g.dfold, 2 * (size_t) g.fold_cap * sizeof(unsigned long long)) != cudaSuccess))
            bail("the tier has no room left for the fold the checking knob asks for");
    }

    // page-locked rows, one set per card. Taken in that card's context so the pointer it will use for the same bytes
    // is named here, once, and never has to be asked for again on a boundary.
    if (!bad) {
        g.land.resize((size_t) NCARD);
        g.free_land.resize((size_t) NCARD);
        g.land_used.resize((size_t) NCARD);
        for (int t = 0; t < NCARD && !bad; ++t) {
            const CardW& cw = m.cards[(size_t) t];
            OnDevice on_card(cw.dev);
            if (!on_card.ok) {
                bail("a card would not answer while the policy reserved its page-locked rows");
                break;
            }
            // eight rows a trade reads down, and eight it writes back: both halves are filled for the whole commit
            // before the card is asked about either, so a card answers a commit once instead of twice per trade.
            if (cudaHostAlloc((void**) &g.ptab[(size_t) t], (size_t) g.k * 16 * sizeof(const char*),
                              cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                bail("a card has no page-locked room for the table scratch the policy asked for");
                break;
            }
            for (int i = 0; i < g.k && !bad; ++i) {
                Land ld;
                if (cudaHostAlloc((void**) &ld.raw, g.lmax[(size_t) t],
                                  cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                    cudaHostGetDevicePointer((void**) &ld.cdev, ld.raw, 0) != cudaSuccess) {
                    if (ld.raw) cudaFreeHost(ld.raw);
                    bail("a card has no page-locked room for the stage rows the policy asked for");
                    break;
                }
                ld.cap = g.lmax[(size_t) t];
                g.land[(size_t) t].push_back(ld);
                g.free_land[(size_t) t].push_back(i);
                g.land_used[(size_t) t].push_back(0);
            }
        }
    }

    // The checking knob's mirror of the five tables a card reads for every expert: a megabyte or so a card,
    // page-locked so the card fills it in one pass of its own stream and the audit reads it with no second copy.
    // Reserved here, once, so a boundary that starts checking never allocates - and never fails because it did.
    if (!bad && g.do_verify) {
        g.audit_base.assign((size_t) NCARD, std::vector<unsigned char>(nidx, 0));
        for (int t = 0; t < NCARD && !bad; ++t) {
            const CardW& cw = m.cards[(size_t) t];
            OnDevice on_card(cw.dev);
            if (!on_card.ok) {
                bail("a card would not answer while the policy reserved the scratch its checking knob asked for");
                break;
            }
            const size_t bytes = nidx * (4 * sizeof(char*) + sizeof(int));
            if (cudaHostAlloc((void**) &g.audit_pin[(size_t) t], bytes,
                              cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                bail("a card has no page-locked room for the table audit the checking knob asked for");
                break;
            }
        }
    }

    // The guard's mirror of the same tables, reserved whatever the checking knob says: what it prevents is a warp
    // faulting on page zero, not a line in a report. Room for a card's gate|up table, its down table, the two host
    // tables it is paired with and its slot table - the host tables because the pair a slot-less expert is supposed
    // to name is exactly what they say, and without them the guard cannot tell "an arrangement" from "an address
    // inside a block that was given back". Plus the two slot numbers of each of the k trades one commit publishes
    // at once. Out of room the guard
    // stands down by itself and the run keeps the behaviour it had before; only the checking knob insists on room,
    // because only it pays for a megabyte of read-back on every trade.
    if (!bad) {
        const size_t guard_bytes = nidx * (4 * sizeof(char*) + sizeof(int));
        const size_t live_bytes = (size_t) g.k * 2 * sizeof(int);
        bool all_guard = true, all_live = true;
        for (int t = 0; t < NCARD; ++t) {
            const CardW& cw = m.cards[(size_t) t];
            OnDevice on_card(cw.dev);
            if (!on_card.ok) break;
            if (!g.guard_pin[(size_t) t] &&
                cudaHostAlloc((void**) &g.guard_pin[(size_t) t], guard_bytes,
                              cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess)
                g.guard_pin[(size_t) t] = nullptr;
            if (!g.live_pin[(size_t) t] &&
                cudaHostAlloc((void**) &g.live_pin[(size_t) t], live_bytes,
                              cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess)
                g.live_pin[(size_t) t] = nullptr;
            if (!g.guard_pin[(size_t) t] || !g.live_pin[(size_t) t]) break;
        }
        for (int t = 0; t < NCARD; ++t) {
            if (!g.guard_pin[(size_t) t]) all_guard = false;
            if (!g.live_pin[(size_t) t]) all_live = false;
        }
        g.guard_n = all_guard ? nidx : 0;
        g.live_cap = all_live ? g.k : 0;
        g.do_heal = all_guard;
        g.do_live = all_live;
        // The guard's own first look, before this policy has moved a pointer: an entry that already held a slot and
        // named no row is the model's arrangement rather than this policy's, so it is exempted the way the audit
        // exempts it - repairing it here would change a layout the run has been answering from since it loaded.
        g.guard_base.assign((size_t) NCARD, std::vector<unsigned char>(nidx, 0));
        if (g.do_heal) {
            heal_slot_tables(m, g, true);
            // A second look, on the mirrors the first look already paid for. The baseline refused to exempt only
            // one finding - an address inside bytes somebody handed back - so this pass can act on that finding
            // and nothing else: every entry the model itself arranged is marked, and every entry that named its
            // own bytes has nothing to say. A stale pinned alias therefore cannot survive into the first window
            // that reads the table, whatever the drop left behind.
            heal_slot_tables(m, g, false);
        }
    }

    if (!bad) {
        for (size_t i = 0; i < nidx; ++i)
            if (c.at[i] >= 0) g.scan.push_back((int) i);
        g.scan_n = g.scan.size();
        g.l1.assign(nidx, 0);
        g.slot.resize((size_t) NCARD);
        g.round = 0;
        g.pend.clear();
        // delay 1: the boundary that chooses a pair stages it while the next round runs, and the boundary after that
        // commits it, so the trade takes effect two rounds later - the same two rounds the offline model prices.
        Conf cf;
        cf.k = g.k;
        cf.hys = hys();
        cf.min_heat = min_heat();
        cf.delay = 1;
        g.core = Core(nidx, cf);
        g.feed_tier = Feed(NL, NEXP, MAXT * TOPK);
        g.feed_host = Feed(NL, NEXP, MAXT * TOPK);
        // set last: with this true every table, stream and row above exists, and the workers' one branch is the only
        // thing a run that unset the knob ever pays.
        g.ready.store(true, std::memory_order_seq_cst);
        std::fprintf(stderr,
                     "fnx: l2: 2q: on: %d pairs, %.1f MiB tier staging, %.1f MiB page-locked on both cards, "
                     "hys %.2f, min heat %.2f%s\n",
                     g.k, (double) g.k * (double) fb / 1048576.0,
                     (double) g.k * (double) (g.lmax[0] + g.lmax[1]) / 1048576.0, cf.hys, cf.min_heat,
                     dyn_mode() >= 2 ? " (the pass-boundary re-lay stands down)" : "");
        // The first look at the tables, before this policy has moved a pointer of its own. Whatever a rule finds
        // here is the model's own arrangement rather than this policy's doing, so it is recorded as an exemption
        // and nothing fails: a knob that stopped the run at startup would only get switched off.
        if (g.do_verify) audit_tables(m, c, g, true);
    } else
        turn_off(g, why);
}

// Phase A. Put this round's newcomers on the tier and take this round's victims down into page-locked rows, on the
// policy's own stream, while the next round runs. Nothing live is written: the arena, at[], the six tables, the two
// pick maps and the host rows are only read here. So while these copies are in flight the cards, the tier's worker
// and the host workers cannot see a byte of it, and a pair that never makes it back is worth nothing but the frame
// it borrowed.
void stage(Model& m, Ctx& c, St& g, const std::vector<Pair>& pick) {
    if (pick.empty()) return;
    OnDevice on_tier(c.dev);
    if (!on_tier.ok) {
        for (const Pair& p : pick) g.core.abandon(p);
        return;
    }
    for (const Pair& p : pick) {
        const int l = p.ni / NEXP;
        if (p.cls < 0 || l < 0 || l >= NL || !g.lay[(size_t) l].ok) {
            g.core.abandon(p);
            continue;
        }
        const Lay& ly = g.lay[(size_t) l];
        const int f = take_frame(g);
        if (f < 0) {
            // every frame is still crossing: the tier is full, which is a ceiling on throughput, not a failure
            ++g.diag.no_frame;
            g.core.abandon(p);
            continue;
        }
        // Take every row before copying anything: a pair that could only fill one card's slice would leave the other
        // card's arena row holding a newcomer it never received, and that is a placement nobody asked for.
        Pend pe;
        pe.ni = p.ni;
        pe.vi = p.vi;
        pe.cls = p.cls;
        pe.frame = f;
        pe.row = p.row;
        bool ready = true;
        for (int t = 0; t < NCARD && ready; ++t) {
            const size_t one = ly.gs[(size_t) t] + ly.ds[(size_t) t];
            const int li = take_land(g, t, p.cls, one);
            if (li < 0) ready = false;
            pe.land[(size_t) t] = li;
        }
        if (!ready) {
            release_pair(g, pe);
            ++g.diag.no_land;
            g.core.abandon(p);
            continue;
        }
        // Ask every card for its rows before a single byte is posted. A pair the host cannot describe needs no copy,
        // and a pair that needs no copy has no business synchronising a stream a hundred pairs ahead of it.
        std::vector<std::vector<Piece>> pc2((size_t) NCARD);
        for (int t = 0; t < NCARD && ready; ++t)
            if (!host_pieces(m.cards[(size_t) t], p.ni, ly, t, pc2[(size_t) t])) ready = false;
        if (!ready) {
            release_pair(g, pe);
            ++g.diag.no_piece;
            g.core.abandon(p);
            continue;
        }
        // Only now is the trade worth posting: the newcomer up into the frame, the victim down into the row that is
        // about to become its home. `posted` is what decides whether a failure has to wait for anything.
        bool posted = false;
        for (int t = 0; t < NCARD && ready; ++t) {
            Land& ld = g.land[(size_t) t][(size_t) pe.land[(size_t) t]];
            size_t pos = ly.pre[(size_t) t];
            for (const Piece& q : pc2[(size_t) t]) {
                if (cudaMemcpyAsync(g.fr[(size_t) f].dev + pos, q.src, q.len, cudaMemcpyHostToDevice, g.cs) !=
                    cudaSuccess) {
                    ready = false;
                    break;
                }
                posted = true;
                pos += q.len;
            }
            if (!ready) break;
            // the victim going down is what makes the trade 1-for-1 in RAM as well as in seats: without it the tier
            // would simply grow, and with DROP_HOST unset there is nowhere for the bytes to go
            if (cudaMemcpyAsync(ld.raw, c.arena + (size_t) p.row + ly.pre[(size_t) t],
                                ly.gs[(size_t) t] + ly.ds[(size_t) t], cudaMemcpyDeviceToHost, g.cs) != cudaSuccess) {
                ready = false;
                break;
            }
            posted = true;
        }
        if (!ready) {
            (void) cudaGetLastError();
            if (posted) (void) cudaStreamSynchronize(g.cs);   // nothing posted: nothing of this pair to wait for
            release_pair(g, pe);
            ++g.diag.no_post;
            g.core.abandon(p);
            continue;
        }
        if (cudaEventRecord(g.fr[(size_t) f].ev, g.cs) != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaStreamSynchronize(g.cs);
            release_pair(g, pe);
            ++g.diag.no_post;
            g.core.abandon(p);
            continue;
        }
        g.pend.push_back(pe);
        ++g.diag.staged;
    }
}

// Phase B. Commit what has landed, at a boundary, waiting for nothing. Everything here runs where the previous
// window's streams have been synchronized and the cards, the tier's worker and the host workers stand still: the
// caller is the same thread that will launch the next window, so while it writes no other thread can post a round.
// A trade whose bytes have not arrived, or whose seat went away underneath it, is put back for the next boundary -
// inference never stops for this policy. Order matters: the arena first (the bytes), then the card's own tables, then
// the tier's at[] and the tables built over it, then the host mirrors, and the pick maps last, because a map going
// live is the only moment another reader is allowed to care.
void commit(Model& m, Ctx& c, St& g, std::vector<Pair>& todo) {
    if (todo.empty()) return;
    if (!dec::quiescent() || !dec::host_idle()) {
        for (const Pair& p : todo) g.core.requeue(p, (int) g.round);
        ++g.diag.deferred;
        return;
    }
    OnDevice on_tier(c.dev);
    if (!on_tier.ok) {
        for (const Pair& p : todo) g.core.requeue(p, (int) g.round);
        ++g.diag.deferred;
        return;
    }
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    const size_t nidx = (size_t) NL * NEXP;
    const auto gs_of = [&](const Pend& pe, int t) { return g.lay[(size_t) (pe.ni / NEXP)].gs[(size_t) t]; };
    const auto ds_of = [&](const Pend& pe, int t) { return g.lay[(size_t) (pe.ni / NEXP)].ds[(size_t) t]; };

    // One trade, and everything it is about to change. Saved before the first write, so anything that fails after a
    // byte has moved can put every byte and every table row back rather than guess.
    struct Move {
        size_t pe = 0;                                   // the borrowed frame and rows, in g.pend
        bool go = false;                                 // committable now
        bool landing = false;                            // the arena write has happened
        bool tables = false;                             // the card tables write has happened
        long long at_ni = -1, at_vi = -1;
        unsigned char de_ni = 0, de_vi = 0;
        std::vector<const char*> old_dev, old_host;      // 8 numbers per card, the order ptab is filled in
    };
    std::vector<Move> mv;
    mv.reserve(todo.size());
    std::vector<unsigned char> drop(g.pend.size(), 0);
    bool defer = false, ok = true;
    const char* why = "";
    double vus = 0.0;      // what FNX_L2_2Q_VERIFY costs, timed apart so commit_us stays the cost of a plain run

    // ---- (1) read-only. Whose copies have landed, and is this still the trade the arena describes?
    for (const Pair& p : todo) {
        const size_t j = find_pend(g, p.ni);
        if (j == g.pend.size()) {
            g.core.abandon(p);
            continue;
        }
        if (cudaEventQuery(g.fr[(size_t) g.pend[j].frame].ev) != cudaSuccess) {
            (void) cudaGetLastError();
            g.core.requeue(p, (int) g.round);   // the frame and the rows stay borrowed; the next boundary asks again
            Move crossing;
            crossing.pe = j;
            mv.push_back(crossing);
            defer = true;
            continue;
        }
        const Pend& pe = g.pend[(size_t) j];
        const int l = pe.ni / NEXP;
        bool fit = l >= 0 && l < NL && g.lay[(size_t) l].ok;
        if (fit) fit = c.at[(size_t) pe.vi] == pe.row && c.at[(size_t) pe.vi] >= 0 && c.at[(size_t) pe.ni] < 0;
        // The seat was chosen before any bank went out, and a lease may have unmapped it since. The address range
        // stays reserved on purpose, so neither the copy nor the publish would raise anything a trader could see -
        // the write would simply land in memory the card already gave somebody else. One read of the ledger answers
        // it, and an unfit pair leaves the way every other unfit pair does: abandoned, frame and RAM rows given back.
        if (fit) fit = banks::span_live((size_t) pe.row, g.lay[(size_t) (pe.ni / NEXP)].need);
        for (int t = 0; t < NCARD && fit; ++t) {
            const std::vector<Land>& lv = g.land[(size_t) t];
            const int li = pe.land[(size_t) t];
            const CardW& cw = m.cards[(size_t) t];
            fit = li >= 0 && (size_t) li < lv.size() &&
                  lv[(size_t) li].cap >= gs_of(pe, t) + ds_of(pe, t) &&
                  g.slot[(size_t) t][(size_t) pe.ni] < 0 && g.slot[(size_t) t][(size_t) pe.vi] < 0 &&
                  cw.cpu_host_gu[(size_t) pe.ni] != nullptr && cw.cpu_host_dn[(size_t) pe.ni] != nullptr;
        }
        if (!fit) {
            release_pair(g, pe);
            drop[j] = 1;
            g.core.abandon(p);
            continue;
        }
        Move run;
        run.pe = j;
        run.go = true;
        run.at_ni = c.at[(size_t) pe.ni];
        run.at_vi = c.at[(size_t) pe.vi];
        if (c.dropped_entry.size() == nidx) {
            run.de_ni = c.dropped_entry[(size_t) pe.ni];
            run.de_vi = c.dropped_entry[(size_t) pe.vi];
        }
        mv.push_back(run);
    }

    // Which trades may be published, in the order they were read. Everything below walks this rather than todo, so
    // one wait can cover the whole commit instead of one wait per trade.
    std::vector<size_t> go;
    for (size_t i = 0; i < mv.size(); ++i)
        if (mv[i].go) go.push_back(i);
    if (ok && go.size() > (size_t) g.k) {
        // one frame per pair is what keeps this from happening; if it ever does, the scratch would be too small
        ok = false;
        why = "more trades were ready than the tier has table scratch for";
    }

    // ---- (1b) FNX_L2_2Q_VERIFY: fold both ends of both halves before a byte moves, one batch for the whole commit.
    //      The card answers the lot in a single wait, the host in a single pass over a single pool of threads. The
    //      first range that disagrees says which end, which layer, which card and which row, and the commit is
    //      withdrawn there and then: a mismatch that only added one to a counter was a stop nobody could act on, and
    //      forty-four silent ones were worse. Timed apart, so commit_us stays what a run without the knob costs.
    std::vector<unsigned long long> sent;   // the host's pair per card and per half: the bytes a trade put up
    if (ok && g.do_verify) {
        const std::chrono::steady_clock::time_point tv0 = std::chrono::steady_clock::now();
        std::vector<FoldReq> req;
        std::vector<HostSeg> hs;
        req.reserve(go.size() * (size_t) NCARD * 2);
        hs.reserve(go.size() * (size_t) NCARD * 2);
        bool shaped = true;
        for (size_t q = 0; q < go.size() && shaped; ++q) {
            const Pend& pe = g.pend[(size_t) mv[go[q]].pe];
            const Lay& ly = g.lay[(size_t) (pe.ni / NEXP)];
            for (int t = 0; t < NCARD && shaped; ++t) {
                const unsigned long long slice = (unsigned long long) (ly.gs[(size_t) t] + ly.ds[(size_t) t]);
                const int down = (int) req.size();
                FoldReq ra;
                ra.dev = c.arena;
                ra.segs[0] = {(unsigned long long) pe.row + (unsigned long long) ly.pre[(size_t) t], slice};
                ra.nseg = 1;
                req.push_back(ra);
                hs.push_back({g.land[(size_t) t][(size_t) pe.land[(size_t) t]].raw, slice, down});
                std::vector<Piece> hp;
                if (!host_pieces(m.cards[(size_t) t], pe.ni, ly, t, hp) || hp.empty() ||
                    (int) hp.size() > g.seg_cap) {
                    shaped = false;
                    break;
                }
                FoldReq rf;
                rf.dev = g.fr[(size_t) pe.frame].dev;
                const int up = (int) req.size();   // the request that comes right after the arena's
                size_t pos = 0;
                for (const Piece& z : hp) {
                    rf.segs[rf.nseg++] = {(unsigned long long) (ly.pre[(size_t) t] + pos), (unsigned long long) z.len};
                    hs.push_back({z.src, (unsigned long long) z.len, up});
                    pos += z.len;
                }
                req.push_back(rf);
            }
        }
        if (!shaped) {
            ok = false;
            if (why[0] == '\0') why = "a trade could not be described the way the checking knob reads it";
        }
        std::vector<unsigned long long> gpu;
        if (ok) ok = arena_fold_batch(g, req, gpu);
        if (ok) host_fold_all(hs, (int) req.size(), sent);
        for (size_t m = 0; m < go.size() && ok; ++m) {
            const Pend& pe = g.pend[(size_t) mv[go[m]].pe];
            const int layer = pe.ni / NEXP;
            for (int t = 0; t < NCARD && ok; ++t) {
                const size_t di = (size_t) m * (size_t) NCARD + (size_t) t;
                const size_t a = di * 4, f = di * 4 + 2;    // the arena's pair, then the frame's
                if (gpu[a] != sent[a] || gpu[a + 1] != sent[a + 1]) {
                    verify_say("down", layer, t, pe.row, sent[a], sent[a + 1], gpu[a], gpu[a + 1]);
                    ++g.diag.verify_bad;
                    ok = false;
                    why = "the bytes an arena row held are not the bytes its page-locked row took";
                } else if (gpu[f] != sent[f] || gpu[f + 1] != sent[f + 1]) {
                    verify_say("up", layer, t, pe.row, sent[f], sent[f + 1], gpu[f], gpu[f + 1]);
                    ++g.diag.verify_bad;
                    ok = false;
                    why = "the bytes a stage frame holds are not the bytes the newcomer's rows hold";
                }
            }
        }
        vus += seconds_since(tv0) * 1000000.0;
    }

    // ---- (1c) the cards stand still, before any of this trade moves. The two waits at the head of commit()
    //      (dec::quiescent(), l2_dec.cu:752 and dec::host_idle(), :946) are counters over the tier worker's and the
    //      host workers' own queues: neither of them knows that a card is still inside a window's deferred L1
    //      copies, and this policy has no way to reach a card's streams - b.st and b.st_tail live in CardBuf
    //      (engine_impl.hpp:31 and :33), on the far side of the engine. Those copies read the page-locked pair
    //      (kernels.cu:1920-1925, kernels.cu:2000-2005), and a dropped-host commit is the one place that pair
    //      changes owner: step (3) writes nullptr or a new row over it and step (9) lends the vacated row to the
    //      next pick. Both 2080 Ti faulting at one address under "window sync" is what that looked like in the
    //      field. The wait is coarse and it is nearly free: the boundary runs right after every card's stream
    //      synchronized (engine_common.cu:900-903, the call at :943), and the rows_out gate in boundary() keeps it
    //      off the rounds a bank hand-back is still crossing. FNX_L2_2Q_QUIESCE=0 takes it back out; the time is
    //      measured into vus so commit_us keeps meaning the trade's own cost.
    if (ok && c.dropped && g.do_quiesce) {
        const std::chrono::steady_clock::time_point tq0 = std::chrono::steady_clock::now();
        for (int t = 0; t < NCARD && ok; ++t) {
            const CardW& cw = m.cards[(size_t) t];
            OnDevice on_card(cw.dev);
            if (!on_card.ok) {
                ok = false;
                break;
            }
            if (cudaDeviceSynchronize() != cudaSuccess) {
                (void) cudaGetLastError();
                ok = false;
                why = "a card would not stop reading while a trade took its page-locked row";
            }
        }
        vus += seconds_since(tq0) * 1000000.0;
    }

    // ---- (2) the arena rows. One stream, one wait: the bytes land while nobody is allowed to read them.
    for (size_t i = 0; i < mv.size() && ok; ++i) {
        if (!mv[i].go) continue;
        const Pend& pe = g.pend[(size_t) mv[i].pe];
        const Lay& ly = g.lay[(size_t) (pe.ni / NEXP)];
        for (int t = 0; t < NCARD; ++t) {
            if (cudaMemcpyAsync(c.arena + (size_t) pe.row + ly.pre[(size_t) t],
                                g.fr[(size_t) pe.frame].dev + ly.pre[(size_t) t], gs_of(pe, t) + ds_of(pe, t),
                                cudaMemcpyDeviceToDevice, g.cs) != cudaSuccess) {
                ok = false;
                break;
            }
        }
        if (ok) mv[i].landing = true;
    }
    if (cudaStreamSynchronize(g.cs) != cudaSuccess) {
        (void) cudaGetLastError();
        ok = false;
    }
    if (ok && g.do_verify) {
        // One fold per card row, batched: what reached the arena must be the bytes (1b) saw going up, so the frame
        // needs no second look and the whole check costs one wait.
        const std::chrono::steady_clock::time_point tv1 = std::chrono::steady_clock::now();
        std::vector<FoldReq> req;
        req.reserve(go.size() * (size_t) NCARD);
        for (size_t q = 0; q < go.size(); ++q) {
            const Pend& pe = g.pend[(size_t) mv[go[q]].pe];
            const Lay& ly = g.lay[(size_t) (pe.ni / NEXP)];
            for (int t = 0; t < NCARD; ++t) {
                FoldReq ra;
                ra.dev = c.arena;
                ra.segs[0] = {(unsigned long long) pe.row + (unsigned long long) ly.pre[(size_t) t],
                              (unsigned long long) (ly.gs[(size_t) t] + ly.ds[(size_t) t])};
                ra.nseg = 1;
                req.push_back(ra);
            }
        }
        std::vector<unsigned long long> gpu;
        ok = arena_fold_batch(g, req, gpu);
        for (size_t m = 0; m < go.size() && ok; ++m) {
            const Pend& pe = g.pend[(size_t) mv[go[m]].pe];
            const int layer = pe.ni / NEXP;
            for (int t = 0; t < NCARD && ok; ++t) {
                const size_t di = (size_t) m * (size_t) NCARD + (size_t) t;
                const size_t g0 = di * 2, s0 = di * 4 + 2;   // this arena row, and what was sent into it
                if (gpu[g0] != sent[s0] || gpu[g0 + 1] != sent[s0 + 1]) {
                    verify_say("post_d2d", layer, t, pe.row, sent[s0], sent[s0 + 1], gpu[g0], gpu[g0 + 1]);
                    ++g.diag.verify_bad;
                    ok = false;
                    why = "the bytes that reached an arena row are not the bytes that were sent";
                }
            }
        }
        vus += seconds_since(tv1) * 1000000.0;
    }

    // ---- (3) the card's four tables. Every trade's eight numbers are read down and every replacement staged on the
    //      card's own stream, and then that stream is waited for once: eight bytes at a time with a wait of its own
    //      each was where a commit spent most of its time. The rules are the pass-boundary re-lay's: an expert that
    //      holds a first-tier slot keeps that slot's pointer, because the slot is what the card reads; only an expert
    //      with no slot follows the row.
    const auto tbl = [&](int t, int w) -> const char** {
        const CardW& cw = m.cards[(size_t) t];
        switch (w) {
            case 0: return (const char**) cw.ec.ep_gu;
            case 1: return (const char**) cw.ec.ep_dn;
            case 2: return (const char**) cw.ec.host_gu;
            default: return (const char**) cw.ec.host_dn;
        }
    };
    // the eight rows one trade touches, in the order ptab is filled in: the newcomer's pair of each table first, then
    // the victim's. Table 0 is gate|up, 1 down, 2 and 3 the page-locked row's halves.
    const auto ent_of = [&](const Pend& pe, int w) { return ((w >> 1) & 1) ? pe.vi : pe.ni; };
    const auto tab_of = [](int w) { return (w & 1) ? (w >> 2 ? 3 : 1) : (w >> 2 ? 2 : 0); };

    // What those eight numbers must become, worked out for every card before a byte moves. nullptr is a value here
    // rather than a hole, so "leave this one as it is" needs a mark of its own - and a page-locked row that went
    // missing is caught on the host, where failing costs no wait, instead of halfway up a stream.
    std::vector<const char*> wval(go.size() * (size_t) NCARD * 8, nullptr);
    std::vector<unsigned char> wput(go.size() * (size_t) NCARD * 8, 0);
    // Which expert follows the page-locked row is a question about the FIRST-TIER SLOT, and the slot belongs to the
    // card. g.slot[] is the mirror read at the head of this boundary; the card promotes and demotes through the
    // window on its own (k_dmz_commit, kernels.cu:1959-1963, k_dmz_commit_tail, kernels.cu:2025-2029, and
    // cache_plan's demote at moe.cuh:155-157), so an expert can hold a slot the mirror never saw. Publish a null
    // pair over that slot and the next warp reads w.ep[e] with no null check at all (moe_w.cuh:9) - which on a
    // 2080 Ti is Xid 13 "Out Of Range Address" under "window sync". So ask the card the two questions this commit
    // is about to answer for, once per card on the stream its tables are exchanged on, and fall back to the mirror
    // only where the card would not answer.
    std::vector<int> live((size_t) go.size() * (size_t) NCARD * 2, 0);
    if (ok && c.dropped) {
        for (size_t q = 0; q < go.size(); ++q) {
            const Pend& pe = g.pend[(size_t) mv[go[q]].pe];
            for (int t = 0; t < NCARD; ++t) {
                live[((size_t) q * (size_t) NCARD + (size_t) t) * 2 + 0] = g.slot[(size_t) t][(size_t) pe.ni];
                live[((size_t) q * (size_t) NCARD + (size_t) t) * 2 + 1] = g.slot[(size_t) t][(size_t) pe.vi];
            }
        }
        if (g.do_live) {
            for (int t = 0; t < NCARD; ++t) {
                const CardW& cw = m.cards[(size_t) t];
                if (!cw.ec.slot_of || !g.live_pin[(size_t) t] || go.size() > (size_t) g.live_cap) continue;
                OnDevice on_card(cw.dev);
                if (!on_card.ok) continue;
                int* pin = g.live_pin[(size_t) t];
                bool asked = true;
                for (size_t q = 0; q < go.size() && asked; ++q) {
                    const Pend& pe = g.pend[(size_t) mv[go[q]].pe];
                    if (cudaMemcpyAsync(pin + q * 2, cw.ec.slot_of + (size_t) pe.ni, sizeof(int),
                                        cudaMemcpyDeviceToHost, g.gst[(size_t) t]) != cudaSuccess)
                        asked = false;
                    else if (cudaMemcpyAsync(pin + q * 2 + 1, cw.ec.slot_of + (size_t) pe.vi, sizeof(int),
                                             cudaMemcpyDeviceToHost, g.gst[(size_t) t]) != cudaSuccess)
                        asked = false;
                }
                if (asked) asked = cudaStreamSynchronize(g.gst[(size_t) t]) == cudaSuccess;
                if (!asked) {
                    (void) cudaGetLastError();
                    continue;
                }
                for (size_t q = 0; q < go.size(); ++q) {
                    live[((size_t) q * (size_t) NCARD + (size_t) t) * 2 + 0] = pin[q * 2 + 0];
                    live[((size_t) q * (size_t) NCARD + (size_t) t) * 2 + 1] = pin[q * 2 + 1];
                }
            }
        }
    }
    if (ok && c.dropped) {
        for (size_t q = 0; q < go.size() && ok; ++q) {
            const Pend& pe = g.pend[(size_t) mv[go[q]].pe];
            for (int t = 0; t < NCARD && ok; ++t) {
                const CardW& cw = m.cards[(size_t) t];
                const Land& ld = g.land[(size_t) t][(size_t) pe.land[(size_t) t]];
                if (!cw.cpu_host_gu[(size_t) pe.ni] || !cw.cpu_host_dn[(size_t) pe.ni] || !ld.cdev) {
                    ok = false;
                    why = "a trade's page-locked row went missing before it was published";
                    break;
                }
                // Phase A copies up to the end of this row, so the row has to be able to hold the bytes: a ledger
                // entry that came back smaller than the shape it was lent for is caught here, on the host, where
                // saying so costs no wait - not a thousand rounds later as a warp faulting on the card.
                if (!ld.raw || ld.cap < gs_of(pe, t) + ds_of(pe, t)) {
                    ok = false;
                    why = "a trade's page-locked row is smaller than the bytes it must hold";
                    break;
                }
                // Two entries claiming part of one page-locked row is the one ledger fault that would publish a
                // real corruption, so the checking knob looks for it before a byte of the commit moves.
                if (g.do_verify && land_clash(g, t, ld.raw, ld.cap, pe.land[(size_t) t])) {
                    ok = false;
                    why = "two trades claim part of the same page-locked row";
                    break;
                }
                const size_t b = ((size_t) q * (size_t) NCARD + (size_t) t) * 8;
                const size_t gs = gs_of(pe, t);
                wput[b + 4] = 1;                                  // the newcomer gave its page-locked row away
                wput[b + 5] = 1;
                wval[b + 6] = ld.cdev;                            // and the victim took the staged one in its place
                wval[b + 7] = ld.cdev + gs;
                wput[b + 6] = 1;
                wput[b + 7] = 1;
                // only an expert with no slot follows the row - and "no slot" is the card's answer above, not the
                // mirror's guess from before the window ran
                if (may_publish_null(live[((size_t) q * (size_t) NCARD + (size_t) t) * 2])) {
                    wput[b + 0] = 1;
                    wput[b + 1] = 1;
                }
                if (may_publish_null(live[((size_t) q * (size_t) NCARD + (size_t) t) * 2 + 1])) {
                    wval[b + 2] = ld.cdev;
                    wval[b + 3] = ld.cdev + gs;
                    wput[b + 2] = 1;
                    wput[b + 3] = 1;
                }
            }
        }
    }
    if (ok && c.dropped) {
        // Both snapshots, taken here and nowhere later. The card's numbers come up from its four tables below;
        // the host's are read straight out of the four mirrors, and step (6) rewrites those in place - a snapshot
        // taken after that has nothing left to name. The eight slots are the order ptab is filled in, and slot 4
        // is the page-locked row the newcomer came out of: its host address and its device address are the two
        // numbers the hand-over in (9) reads, and nothing else in this file pairs those two.
        for (size_t q = 0; q < go.size(); ++q) {
            const Pend& pe = g.pend[(size_t) mv[go[q]].pe];
            mv[go[q]].old_dev.assign((size_t) NCARD * 8, nullptr);
            mv[go[q]].old_host.assign((size_t) NCARD * 8, nullptr);
            for (int t = 0; t < NCARD; ++t) {
                const CardW& cw = m.cards[(size_t) t];
                mv[go[q]].old_host[(size_t) t * 8 + 0] = cw.ec_host_gu[(size_t) pe.ni];
                mv[go[q]].old_host[(size_t) t * 8 + 1] = cw.ec_host_dn[(size_t) pe.ni];
                mv[go[q]].old_host[(size_t) t * 8 + 2] = cw.ec_host_gu[(size_t) pe.vi];
                mv[go[q]].old_host[(size_t) t * 8 + 3] = cw.ec_host_dn[(size_t) pe.vi];
                mv[go[q]].old_host[(size_t) t * 8 + 4] = cw.cpu_host_gu[(size_t) pe.ni];
                mv[go[q]].old_host[(size_t) t * 8 + 5] = cw.cpu_host_dn[(size_t) pe.ni];
                mv[go[q]].old_host[(size_t) t * 8 + 6] = cw.cpu_host_gu[(size_t) pe.vi];
                mv[go[q]].old_host[(size_t) t * 8 + 7] = cw.cpu_host_dn[(size_t) pe.vi];
            }
        }
        for (int t = 0; t < NCARD && ok; ++t) {
            const CardW& cw = m.cards[(size_t) t];
            OnDevice on_card(cw.dev);
            if (!on_card.ok) {
                ok = false;
                break;
            }
            char* pt = (char*) g.ptab[(size_t) t];
            for (size_t q = 0; q < go.size() && ok; ++q) {        // down: what the four tables say right now
                const Pend& pe = g.pend[(size_t) mv[go[q]].pe];
                for (int w = 0; w < 8 && ok; ++w) {
                    const char* const* src = tbl(t, tab_of(w)) + (size_t) ent_of(pe, w);
                    if (cudaMemcpyAsync(pt + ((size_t) q * 8 + (size_t) w) * sizeof(const char*), (void*) src,
                                        sizeof(const char*), cudaMemcpyDeviceToHost, g.gst[(size_t) t]) != cudaSuccess)
                        ok = false;
                }
            }
            for (size_t q = 0; q < go.size() && ok; ++q) {        // up: one stream, so this runs after every read
                const Pend& pe = g.pend[(size_t) mv[go[q]].pe];
                const size_t b = ((size_t) q * (size_t) NCARD + (size_t) t) * 8;
                char* wt = pt + ((size_t) g.k + q) * 8 * sizeof(const char*);
                for (int w = 0; w < 8; ++w) ((const char**) wt)[w] = wval[b + (size_t) w];
                for (int w = 0; w < 8 && ok; ++w) {
                    if (!wput[b + (size_t) w]) continue;
                    char* dst = (char*) tbl(t, tab_of(w)) + (size_t) ent_of(pe, w) * sizeof(const char*);
                    if (cudaMemcpyAsync(dst, wt + (size_t) w * sizeof(const char*), sizeof(const char*),
                                        cudaMemcpyHostToDevice, g.gst[(size_t) t]) != cudaSuccess)
                        ok = false;
                }
            }
            if (ok) ok = cudaStreamSynchronize(g.gst[(size_t) t]) == cudaSuccess;
            if (!ok) {
                (void) cudaGetLastError();
                if (why[0] == '\0') why = "a card would not hand the trade its table rows";
                break;
            }
            for (size_t q = 0; q < go.size(); ++q)
                for (int w = 0; w < 8; ++w)
                    mv[go[q]].old_dev[(size_t) t * 8 + (size_t) w] = ((const char**) pt)[(size_t) q * 8 + (size_t) w];
        }
        // undoable only once every card has answered: a half-filled old_dev is worse than none, because relayout()
        // rebuilds the tables from the model, while a half-read old number would be written back over them.
        if (ok)
            for (size_t q = 0; q < go.size(); ++q) mv[go[q]].tables = true;
    }

    // ---- (4) the tier's own map of the arena. From here at[] describes the row the newcomer's bytes sit in, which
    //      is what the arena write above made true; the victim's seat is gone, and with FNX_L2_DROP_HOST>0 the victim
    //      keeps a host copy of its own (the staged row below), so the counts relay_picks() prints cannot drift.
    if (ok) {
        for (size_t i = 0; i < mv.size(); ++i) {
            if (!mv[i].go) continue;
            const Pend& pe = g.pend[(size_t) mv[i].pe];
            c.at[(size_t) pe.ni] = pe.row;
            c.at[(size_t) pe.vi] = -1;
            if (c.dropped_entry.size() == nidx) {
                c.dropped_entry[(size_t) pe.ni] = c.dropped ? 1 : 0;
                c.dropped_entry[(size_t) pe.vi] = 0;
            }
        }
    }

    // ---- (5) the tier worker's own two tables, over the rows that moved. patch_rows() reads at[] rather than
    //      guessing, so it has to come after (4) and before anything else looks at a pick.
    std::vector<int> idxs;
    idxs.reserve(mv.size() * 2);
    for (size_t i = 0; i < mv.size(); ++i) {
        if (!mv[i].go) continue;
        const Pend& pe = g.pend[(size_t) mv[i].pe];
        idxs.push_back(pe.ni);
        idxs.push_back(pe.vi);
    }
    if (ok) {
        for (int t = 0; t < NCARD; ++t) {
            if (!dec::patch_rows(t, idxs.data(), idxs.size())) {
                ok = false;
                break;
            }
        }
        if (!ok && why[0] == '\0') why = "the tables over the moved rows would not go back up";
    }

    // ---- (6) the host mirrors of the same four numbers. Nothing reads these while a round is running, but they are
    //      the names the next pass boundary will re-publish from, so they follow the card tables exactly.
    if (ok && c.dropped) {
        for (int t = 0; t < NCARD; ++t) {
            CardW& cw = m.cards[(size_t) t];
            for (size_t i = 0; i < mv.size(); ++i) {
                if (!mv[i].go) continue;
                const Pend& pe = g.pend[(size_t) mv[i].pe];
                const Land& ld = g.land[(size_t) t][(size_t) pe.land[(size_t) t]];
                cw.ec_host_gu[(size_t) pe.vi] = ld.cdev;
                cw.ec_host_dn[(size_t) pe.vi] = ld.cdev + gs_of(pe, t);
                cw.ec_host_gu[(size_t) pe.ni] = nullptr;
                cw.ec_host_dn[(size_t) pe.ni] = nullptr;
                cw.cpu_host_gu[(size_t) pe.vi] = ld.raw;
                cw.cpu_host_dn[(size_t) pe.vi] = ld.raw + gs_of(pe, t);
                cw.cpu_host_gu[(size_t) pe.ni] = nullptr;
                cw.cpu_host_dn[(size_t) pe.ni] = nullptr;
            }
        }
    }

    // ---- (7) the pick maps, last. A map row going live is the only moment another reader is allowed to care about
    //      a trade, so everything above has to be true before this loop starts; it is the same ordering relayout()
    //      uses at a pass boundary, one byte per entry.
    if (ok) {
        for (int t = 0; t < NCARD; ++t) {
            if (!dec::patch_map(t, idxs.data(), idxs.size())) {
                ok = false;
                break;
            }
        }
        if (!ok && why[0] == '\0') why = "a card's pick map would not follow the trade";
    }

    // ---- (8) nothing published half-way: put every byte and every row back, and stop the policy for the run.
    if (!ok) {
        if (why[0] == '\0') why = "the trade could not be published";
        for (size_t i = 0; i < mv.size(); ++i) {
            if (!mv[i].landing) continue;
            const Pend& pe = g.pend[(size_t) mv[i].pe];
            const Lay& ly = g.lay[(size_t) (pe.ni / NEXP)];
            for (int t = 0; t < NCARD; ++t) {
                const Land& ld = g.land[(size_t) t][(size_t) pe.land[(size_t) t]];
                if (cudaMemcpy(c.arena + (size_t) pe.row + ly.pre[(size_t) t], ld.raw, ly.gs[(size_t) t] + ly.ds[(size_t) t],
                               cudaMemcpyHostToDevice) != cudaSuccess) {
                    (void) cudaGetLastError();
                }
            }
        }
        for (size_t i = 0; i < mv.size(); ++i) {
            if (!mv[i].tables) continue;
            const Pend& pe = g.pend[(size_t) mv[i].pe];
            if (mv[i].old_dev.size() != (size_t) NCARD * 8) continue;
            for (int t = 0; t < NCARD; ++t) {
                const CardW& cw = m.cards[(size_t) t];
                OnDevice on_card(cw.dev);
                if (!on_card.ok) continue;
                for (int w = 0; w < 8; ++w) {
                    const size_t ent = (size_t) ent_of(pe, w);
                    void* dst = (void*) ((char*) tbl(t, tab_of(w)) + ent * sizeof(const char*));
                    if (cudaMemcpy(dst, &mv[i].old_dev[(size_t) t * 8 + (size_t) w], sizeof(const char*),
                                   cudaMemcpyHostToDevice) != cudaSuccess) {
                        (void) cudaGetLastError();
                    }
                }
            }
        }
        for (size_t i = 0; i < mv.size(); ++i) {
            if (!mv[i].go) continue;
            const Pend& pe = g.pend[(size_t) mv[i].pe];
            c.at[(size_t) pe.ni] = mv[i].at_ni;
            c.at[(size_t) pe.vi] = mv[i].at_vi;
            if (c.dropped_entry.size() == nidx) {
                c.dropped_entry[(size_t) pe.ni] = mv[i].de_ni;
                c.dropped_entry[(size_t) pe.vi] = mv[i].de_vi;
            }
        }
        if (c.dropped) {
            for (int t = 0; t < NCARD; ++t) {
                CardW& cw = m.cards[(size_t) t];
                for (size_t i = 0; i < mv.size(); ++i) {
                    // The mirrors moved exactly when the card tables did, and they come back out of the same
                    // snapshot: an empty one would write eight nullptrs over rows that were never touched, which
                    // is how this loop stayed a silent no-op while the hand-over below read the same empty vector.
                    if (!mv[i].go || !mv[i].tables || mv[i].old_host.size() != (size_t) NCARD * 8) continue;
                    const Pend& pe = g.pend[(size_t) mv[i].pe];
                    cw.ec_host_gu[(size_t) pe.ni] = mv[i].old_host[(size_t) t * 8 + 0];
                    cw.ec_host_dn[(size_t) pe.ni] = mv[i].old_host[(size_t) t * 8 + 1];
                    cw.ec_host_gu[(size_t) pe.vi] = mv[i].old_host[(size_t) t * 8 + 2];
                    cw.ec_host_dn[(size_t) pe.vi] = mv[i].old_host[(size_t) t * 8 + 3];
                    cw.cpu_host_gu[(size_t) pe.ni] = mv[i].old_host[(size_t) t * 8 + 4];
                    cw.cpu_host_dn[(size_t) pe.ni] = mv[i].old_host[(size_t) t * 8 + 5];
                    cw.cpu_host_gu[(size_t) pe.vi] = mv[i].old_host[(size_t) t * 8 + 6];
                    cw.cpu_host_dn[(size_t) pe.vi] = mv[i].old_host[(size_t) t * 8 + 7];
                }
            }
        }
        (void) dec::relayout();
        for (size_t i = 0; i < mv.size(); ++i) {
            if (!mv[i].go) continue;
            const Pend& pe = g.pend[(size_t) mv[i].pe];
            release_pair(g, pe);
            drop[mv[i].pe] = 1;
            for (const Pair& p : todo)
                if (p.ni == pe.ni) {
                    g.core.abandon(p);
                    break;
                }
        }
        turn_off(g, why);
    }

    // ---- (9) the hand-over, and only once the trade is a fact. The staged row does not go back to the free list:
    //      it is the victim's home in page-locked memory now, and the row the newcomer came out of takes its place
    //      on the list, sized to the bytes that row actually holds. So a commit neither loses a row nor grows the
    //      pool by one byte, which is what makes this RAM-neutral the way sec.9.12 asks for it.
    if (ok) {
        bool any = false;
        bool unnamed = false;
        for (size_t i = 0; i < mv.size(); ++i) {
            if (!mv[i].go) continue;
            const Pend pe = g.pend[(size_t) mv[i].pe];   // a copy: the row lists below grow
            // Eight numbers per card on each side, or the hand-over cannot be described at all. A vector nobody
            // filled reads back as nullptr rather than as a failure - which is what put the faulting byte at
            // address 0x20 - so the size is checked here instead of trusting whoever filled it.
            const bool named = mv[i].old_host.size() >= (size_t) NCARD * 8 &&
                               mv[i].old_dev.size() >= (size_t) NCARD * 8;
            if (c.dropped && named) {
                // The row that held the newcomer becomes the victim's home, sized by the same rule host_pieces()
                // used to copy it: the two slices together when they sit together, otherwise only the block this one
                // address names. arm() sizes a row for the largest layer on its card, so a smaller layer's commit
                // must not hand back a spare claiming bytes nobody gave it - that is the row a later pick would
                // copy past the end of. The answer is checked, because a row nobody can name is a row nobody may
                // lend again; both cards are still handed back even after a miss, so the ledger stays consistent.
                for (int t = 0; t < NCARD; ++t) {
                    const char* hg = mv[i].old_host[(size_t) t * 8 + 4];
                    const size_t gs = gs_of(pe, t), ds = ds_of(pe, t);
                    const RowBytes rb = vacated_row(hg, mv[i].old_host[(size_t) t * 8 + 5], gs, ds);
                    // While the bank lease still answers this newcomer from L3, the bytes it vacated are the lease's
                    // own held RAM, not one of this ledger's page-locked rows: the lease releases them the moment the
                    // row is home, so naming them would put a lendable row over memory that is about to go away.
                    if (!hand_back_land(g, t, pe.land[(size_t) t], const_cast<char*>(hg),
                                        const_cast<char*>(mv[i].old_dev[(size_t) t * 8 + 4]), rb.cap,
                                        rb.whole ? pe.cls : -1, banks::holds_row(pe.ni)))
                        unnamed = true;
                }
            } else if (c.dropped) {
                // Nothing names the vacated row, so it stays borrowed instead of going back on the list: it is the
                // victim's home now, and a spare that points at nothing would let a later pick stage bytes over a
                // row the victim still reads. No row is lost and none is freed twice; the policy stops for the run.
                unnamed = true;
            } else {
                for (int t = 0; t < NCARD; ++t) give_land(g, t, pe.land[(size_t) t]);
            }
            for (const Pair& p : todo)
                if (p.ni == pe.ni) {
                    g.core.promote(p, (int) g.round);
                    break;
                }
            // the scan set is what select() walks first: the victim gave up its arena seat, the newcomer took it
            for (size_t q = 0; q < g.scan_n; ++q) {
                if (g.scan[q] != pe.vi) continue;
                g.scan[q] = g.scan[g.scan_n - 1];
                --g.scan_n;
                break;
            }
            g.scan.resize(g.scan_n);
            g.scan.push_back(pe.ni);
            ++g.scan_n;
            give_frame(g, pe.frame);
            // and the trade is a fact, so its seat in pend[] goes with it. Left behind, the next boundary found
            // the same pair a second time and handed back a frame and rows it had already given away.
            drop[mv[i].pe] = 1;
            any = true;
        }
        if (any) {
            ++g.diag.committed;
            const double total = seconds_since(t0) * 1000000.0;
            const double net = total > vus ? total - vus : 0.0;
            g.diag.us_sum += net;
            if (net > g.diag.us_max) g.diag.us_max = net;
            g.diag.vus_sum += vus;
            if (vus > g.diag.vus_max) g.diag.vus_max = vus;
        }
        if (unnamed) turn_off(g, "a committed trade could not name the row it handed back");
    }
    if (defer) ++g.diag.deferred;

    // ---- (10) settle the crossing list: a row that was answered, refused or lost is no longer waiting.
    settle_pend(g, drop);
}

// The run's last line. The state is deliberately leaked (see qs()), so this still has both when the process ends
// after the engine is gone, and the numbers it prints are the ones the periodic lines printed, finished.
struct Farewell {
    ~Farewell() {
        St& g = qs();
        std::lock_guard<std::mutex> lock(g.mu);
        if (g.diag.rounds != 0) report(g, "final");
    }
} farewell;

}  // namespace

void arm(Model& m) {
    // the unset knob's one branch: unset means nothing gets reserved - no stream, no stage frame, no page-locked
    // row - and every hook the decode path reads stays the flag it was born with, so the run is the same run.
    if (on() == 0) return;
    try {
        do_arm(m);
    } catch (...) {
        // a reservation that threw is the same outcome as a knob nobody set: one line, and the placement stays put
        std::fprintf(stderr, "fnx: l2: 2q: off: the policy could not reserve what it asked for%c", 10);
    }
}

bool live() { return qs().ready.load(std::memory_order_acquire); }

void note_tier(int layer, const int* ids, int n) {
    St& g = qs();
    if (!g.ready.load(std::memory_order_acquire)) return;   // the one branch the decode path pays for
    g.feed_tier.note(layer, ids, n);
}

void note_miss(int layer, const int* ids, int n) {
    St& g = qs();
    if (!g.ready.load(std::memory_order_acquire)) return;
    g.feed_host.note(layer, ids, n);
}

// how much of one boundary the empty seats may take. A fill is a copy-engine job per row at a standstill, so the
// cost is a bounded piece of one round; the defaults keep that below what one token is worth, and the caps keep a
// mis-set knob from turning a boundary into the bulk restore the empty hand-back exists to avoid. Never throws.
long long refill_cap(const char* name, long long def, long long hi) {
    try {
        const long long v = env_int(name, def);
        if (v <= 0) return 0;
        return v > hi ? hi : v;
    } catch (const std::exception&) {
        return def;
    }
}

// One decode round has ended and every reader of the arena stands still. This is the only place the policy thinks,
// and it never blocks: it commits what has already landed, folds this window's observations into the heat, and asks
// for the next pair only while a stage frame is free. A round that finds nothing to do costs one lock and one pass
// over two small arrays.
void boundary(Model& m) {
    St& g = qs();
    if (!g.ready.load(std::memory_order_acquire)) return;
    std::lock_guard<std::mutex> lock(g.mu);
    // A bank lease stops this boundary outright: a lease rewrites the bank table - the first cuMemUnmap can land
    // while a commit is halfway through a pair - so trading inside one is the corruption case. Rows that are merely
    // out are the sharper half of the same story, and they are gated below rather than here: while a demote is still
    // parking rows, or an empty promote is still handing mapped seats back unclaimed, the cards keep answering from
    // the tables a commit is about to rewrite, and the page-locked row a commit hands back is a row a card may still
    // be reading (k_cache_copy, kernels.cu:1920-1925, and its deferred twin on b.st_tail, kernels.cu:2000-2005).
    // Filling those seats goes on either way, because refilling is the part a borrower left behind and it moves no
    // expert's numbers.
    if (!g.ready.load(std::memory_order_seq_cst) || g.prefill || g.off_forever ||
        banks_lease.load(std::memory_order_acquire) > 0) return;
    Ctx& c = shared();
    const size_t nidx = (size_t) NL * NEXP;
    if (!c.ok || c.at.size() != nidx) return;
    ++g.round;
    ++g.diag.rounds;

    std::vector<Pair> todo;
    g.core.due((int) g.round, todo);
    // worth keeping the slot tables warm: a run that has a trade crossing, or a candidate worth a trade, is a run
    // that will need them again next round. A run with none of the three pays nothing at all.
    const bool live_now = !todo.empty() || g.core.inflight() > 0 || g.core.candidates() > 0;
    const char* why = "";
    if (live_now && !read_slots(m, g, &why)) {
        for (const Pair& p : todo) g.core.requeue(p, (int) g.round);
        turn_off(g, why);
        return;
    }
    // Trading stops while part of the arena is out. A trade moves a resident expert's bytes out into page-locked RAM
    // and pulls a newcomer in, and both halves of it end somewhere a card is looking: step (3) publishes the four
    // numbers over the moved rows, and step (9) hands the newcomer's page-locked row back to the ledger, where the
    // next pick lends it out again. None of that is safe while a demote is still parking rows or an empty promote is
    // still leaving seats mapped and unclaimed, because the copy that reads a page-locked row runs on the card's own
    // streams (b.st, and b.st_tail for the deferred half) and the boundary has no way to wait for those from here.
    // requeue() is what the core's own "the cards are still busy" answer is (l2_q2_core.hpp:284-292), so a due pair
    // loses nothing by waiting one more boundary; the claims on its seat and its newcomer stay exactly as they were.
    const long long lease_now = banks_lease.load(std::memory_order_acquire);   // a lease may have been taken since the gate
    const bool trade = trade_allowed(banks::rows_out(), lease_now);
    const bool fill = refill_allowed(banks::rows_out(), lease_now);
    const long long committed_before = g.diag.committed;
    if (!todo.empty()) {
        if (trade) commit(m, c, g, todo);
        else for (const Pair& p : todo) g.core.requeue(p, (int) g.round);
    }

    // the window's observations, against the placement as it stands now: an expert a card picked out of the arena is
    // not a candidate, and one that fell to the host (or to a first-tier slot) is counted the way the dry-run counts
    const auto feed = [&](int l, int n, const int* ids) {
        for (int q = 0; q < n; ++q)
            g.core.note_entry((int) g.round, (size_t) l * (size_t) NEXP + (size_t) ids[q], c.at.data(), g.l1.data());
    };
    g.feed_tier.drain(feed);
    g.feed_host.drain(feed);
    g.core.end_window();

    // The hand-back that wrote nothing leaves seats behind: mapped arena memory that owns nobody, which is exactly
    // where the next hot expert should go. Filling it is not the borrower's job - the borrower has already gone -
    // and it must not be a bulk restore either, so the rows walk back in on the tier's own schedule, hottest first,
    // a bounded handful per boundary. With nothing parked this answers 0 at its first branch: a run that never
    // demoted pays one atomic read and changes nothing at all.
    // refill_allowed() is the question the refill asks: a lease closes it with the rest of the round, rows that
    // are merely out do not - those empty seats are what the refill exists for.
    long long filled = 0;
    if (fill && banks::rows_out() > 0) {
        static const long long rows_cap = refill_cap("FNX_L2_BANK_REFILL_ROWS", 4, 64);
        static const long long mib_cap = refill_cap("FNX_L2_BANK_REFILL_MIB", 96, 1024);
        if (rows_cap > 0 && mib_cap > 0) filled = banks::refill_parked(m, (int) rows_cap, mib_cap * (long long) MIB);
    }
    // Step 8z Phase O1 (2): the seats that own NOBODY. rows_out() and seats_free() both count the parked records a
    // refill above owns, so a span with no record -- the arena tail, or a record drop_stale() retired -- is invisible
    // to those numbers and had nothing filling it. Same safe budget as the parked refill above, same one call from
    // the same standstill, and nothing at all for a run with FNX_L2_BANK_MIB off or FNX_L2_SEAT_FILL=0.
    // No ranking is named here, so the arena's own entry order decides: at a decode standstill this round has no
    // pick map to read, and an unowned seat filled with ANY row is a row the next window stops fetching from L3.
    int seat_rows = 0;
    long long seat_landed = 0;
    if (fill) {
        seat_rows = (int) refill_cap("FNX_L2_BANK_REFILL_ROWS", 4, 64);
        const long long seat_mib = refill_cap("FNX_L2_BANK_REFILL_MIB", 96, 1024);
        seat_landed = fill_empty_seats(m, nullptr, seat_rows, seat_mib * (long long) MIB, "2Q boundary");
    }
    if (!live_now) return;

    // The long check of everything a card reads, at a standstill and once every kReportEvery rounds. It waits for
    // the card, so it belongs here and not inside commit(): a checking run would otherwise pay a megabyte of
    // read-back on every trade, and commit_us would stop meaning anything. The audit line lands just before the
    // periodic line below, so the same window shows both.
    if (g.do_verify && g.diag.rounds % kReportEvery == 0) {
        audit_tables(m, c, g, false);
        if (!g.ready.load(std::memory_order_seq_cst)) return;
    }

    const int room = (int) g.free_fr.size();
    // Empty seats go first. A trade moves a resident out into page-locked RAM to make room for a newcomer, so while
    // this boundary just landed a parked row *and* the lease still says mapped arena is waiting unclaimed, the seat
    // is worth more than the swap: fill it, and take the trade next round. The order is self-limiting, not a stall -
    // a refill that lands nothing (no RAM ready, a lease crossing, the cap reached) reports 0 and trading resumes,
    // and once the seats are gone seats_free() says so and nothing is held back any more.
    // Phase O1 (2) widens that same rule to the seats seats_free() cannot see: a seat fill that landed its WHOLE cap
    // is a fill with seats still behind it, so this round lands rows and the trade waits for the next one. A fill
    // that landed less than its cap found no seat left that a row fits into (or a supply that could not answer), and
    // trading resumes on the spot -- so the deferral is bounded by the caps, never by the arena.
    const bool seats_wait = banks::seats_free() > 0 || seat_landed >= (long long) seat_rows;
    if (room > 0 && trade && !((filled > 0 || seat_landed > 0) && seats_wait)) {
        std::vector<Pair> pick;
        g.core.select((int) g.round, c.at.data(), g.cls.data(), g.l1.data(), room,
                      g.scan_n ? g.scan.data() : nullptr, g.scan_n, pick, banks::parked_bits(),
                      banks::parked_words());
        stage(m, c, g, pick);
    }
    // The guard, at the one point in a round every card has answered and nobody is reading the tables (every
    // card's stream synchronized just above engine_common.cu:900-903, and no worker is between windows). It runs
    // after a commit published rows - the moment a null pair could have gone over a slot the card took during the
    // window - and otherwise on the periodic line, so a table a pass moved is still caught well before the next
    // chapter's window reads it.
    if (g.do_heal && (g.diag.committed != committed_before || g.diag.rounds % kReportEvery == 0))
        heal_slot_tables(m, g, false);
    if (g.diag.rounds % kReportEvery == 0) report(g, nullptr);
}

// A bank hand-back needs the policy to have nothing in flight. One lock, one release: the caller keeps the bank
// table's mutex, not this one, so a decode round that arrives during the hand-back walks past the gate above
// instead of queueing behind gigabytes of D2H.
void drain_for_banks() {
    St& g = qs();
    std::lock_guard<std::mutex> lock(g.mu);
    // The lock says nothing is staged or committed any more; it does not say the tier's stream is finished with
    // what an earlier round put on it. The first cuMemUnmap of the hand-back can land as soon as this returns
    // (l2_banks.cu:162-165) and the address it unmaps is still readable - mapped, but with no backing - so a tier
    // copy crossing that window faults on it. prefill_begin() waits for the same stream for the same reason.
    if (g.cs) {
        OnDevice on_tier(shared().dev);
        if (on_tier.ok) {
            (void) cudaStreamSynchronize(g.cs);
            (void) cudaGetLastError();
        }
    }
}

// A prefill pass is about to run. It re-plans the streamed slots and may re-lay the arena, so anything still
// crossing is dropped rather than waited for: nothing has been committed, so the arena, at[] and every table are
// exactly as the last boundary left them, and the borrowed frame and rows are the only thing to hand back.
void prefill_begin() {
    St& g = qs();
    std::lock_guard<std::mutex> lock(g.mu);
    if (g.ready.load(std::memory_order_seq_cst)) {
        // The copies still on the policy's stream come first. Nothing below this line hands a frame or a row back
        // before they are done: the wait is what makes "back on the free list" mean "nobody is reading it any
        // more", and every other user of this stream takes the same lock, so no pick can run ahead of it either.
        if (g.cs) {
            OnDevice on_tier(shared().dev);
            if (on_tier.ok) {
                (void) cudaStreamSynchronize(g.cs);
                (void) cudaGetLastError();
            }
        }
        std::vector<Pair> freed;
        g.core.clear_pending(&freed);
        // One walk of pend[] decides each entry on its own: the ones the core has just let go are handed back
        // exactly once, the ones it did not are kept, and the survivors become the list. Reaching them through the
        // first match of a ni released the wrong entry whenever two shared a name, and leaving a released pair on
        // the list handed back a frame the next trade had already taken again - two trades over one stage frame.
        drop_let_go(g.pend, freed, [&](const Pend& pe) { release_pair(g, pe); });
    }
    g.prefill = true;   // set even when the policy never armed, so the guard always clears what it set
}

// The pass is over. Its boundary re-lay (and FNX_L2_PF itself) may have moved arena rows, so the seat list the next
// select() walks is rebuilt from at[] rather than trusted from before.
void prefill_end() {
    St& g = qs();
    std::lock_guard<std::mutex> lock(g.mu);
    g.prefill = false;
    if (!g.ready.load(std::memory_order_seq_cst)) return;
    const Ctx& c = shared();
    const size_t nidx = (size_t) NL * NEXP;
    if (!c.ok || c.at.size() != nidx) return;
    g.scan.clear();
    for (size_t i = 0; i < nidx; ++i)
        if (c.at[i] >= 0) g.scan.push_back((int) i);
    g.scan_n = g.scan.size();
}

// The heat, handed out without taking this policy's lock. Somebody else's fill - the empty seats a bank hand-back
// left - ranks with it once per candidate and must never wait on a boundary for the answer. ready and off_forever
// are the same atomics every early branch here already reads, Core::hot() is const and decays nothing, and the
// round counter is the one this policy publishes at its own boundary. The answer may be a round old, which is what
// an ordering hint is allowed to be; what the bytes may hold is decided by the ledger, never by the heat. A
// negative answer means "this run has no heat for that row at all", which sorts last.
double heat_hint(size_t i) {
    St& g = qs();
    if (!g.ready.load(std::memory_order_acquire) || g.off_forever || i >= (size_t) NL * NEXP) return -1.0;
    return g.core.hot(i, (int) g.round);
}
}  // namespace q2

// ------------------------------------------------------------------ FNX_L2_BANK_MIB: who owns the tier right now
void banks_lease_begin() {
    if (banks_lease.fetch_add(1, std::memory_order_acq_rel) > 0) return;   // an inner lease: already held
    // Two hand-offs, in the order every other path here already uses (traders first, bank table after - the bank
    // table's holder never reaches for a trader). relay_picks() runs on the request thread and boundary() on the
    // decode thread: a trade that started before the flag went up is finished by the time both locks are ours.
    std::lock_guard<std::mutex> relay_lock(banks_lease_mu);
    q2::drain_for_banks();
}

void banks_lease_end() {
    if (banks_lease.fetch_sub(1, std::memory_order_acq_rel) <= 1)
        banks_lease.store(0, std::memory_order_release);   // the outermost lease is the one that ends it
}

bool banks_lease_held() {
    // Only the lease. Rows still answering from L3 is the normal state of a tier that lent part of the card and kept
    // serving from the rest; it is not a reason for a trader or the prompt path to stop. The lease is the window in
    // which the bank table itself is moving, and that is the one thing they have to step around.
    return banks_lease.load(std::memory_order_acquire) > 0;
}

// ------------------------------------------------------------------ lane 1: which queue the hit maths ride
// FNX_L2_HIT_PRIORITY: "high" (unset), "default", "low" - the same shape FNX_ST2_PRIO uses (engine.cu), read the
// same lower-cased way. cudaDeviceGetStreamPriorityRange's SECOND answer is the greatest priority, which is the
// most negative number the driver hands out, so the two ends must never be swapped. The hit lanes ask for the
// greatest end because their grid is a handful of blocks: what they compete for is the launch slot, not the SMs,
// while a borrower's kernels are the long ones that hold an SM for milliseconds. Priority stays a hint: no range,
// an empty range, a refused request and an unreadable name all get the plain non-blocking queue this code used
// before, so a card that cannot grant a priority loses nothing but the preference.
//
// What FNX_L2_HIT_PRIORITY asked for: 1 = the greatest end, 2 = the least end, 0 = the plain queue. -1 means the
// name could not be read, which asks for the greatest end and says so in the line below rather than throwing: a
// decode lane that will not start is a server that does not answer, and one typo in an environment variable is
// not worth that.
int hit_prio_choice() {
    const char* v = std::getenv("FNX_L2_HIT_PRIORITY");
    if (!v) return 1;
    char name[16] = {0};
    size_t n = 0;
    for (; v[n] != '\0' && n + 1 < sizeof(name); ++n)
        name[n] = (v[n] >= 'A' && v[n] <= 'Z') ? (char) (v[n] - 'A') : v[n];
    if (std::strcmp(name, "high") == 0) return 1;
    if (std::strcmp(name, "default") == 0) return 0;
    if (std::strcmp(name, "low") == 0) return 2;
    return -1;
}

int hit_stream_open(void** out, const char* who) {
    if (!out) return -1;
    *out = nullptr;
    const int asked = hit_prio_choice();
    const int want = asked < 0 ? 1 : asked;
    cudaStream_t* stream = reinterpret_cast<cudaStream_t*>(out);
    int pri_lo = 0, pri_hi = 0;
    int got = 0;   // 0 = the plain queue, whatever was asked for
    if (want != 0) {
        // The range first: the greatest end is the SECOND answer, and only once both ends are known may either one
        // be asked for. An empty range (pri_lo == pri_hi) means the driver has one queue, so the plain stream below
        // is the same queue with one fewer call.
        if (cudaDeviceGetStreamPriorityRange(&pri_lo, &pri_hi) != cudaSuccess || pri_lo == pri_hi
            || cudaStreamCreateWithPriority(stream, cudaStreamNonBlocking, (want == 1) ? pri_hi : pri_lo) != cudaSuccess) {
            if (cudaStreamCreateWithFlags(stream, cudaStreamNonBlocking) != cudaSuccess) return -1;
        } else got = want;
    } else if (cudaStreamCreateWithFlags(stream, cudaStreamNonBlocking) != cudaSuccess) return -1;
    const char* lane = (got == 1) ? "greatest priority" : (got == 2) ? "least priority" : "plain queue";
    if (asked < 0)
        std::fprintf(stderr, "fnx: %s: hit lane: %s (FNX_L2_HIT_PRIORITY names none of high, default, low)%s",
                     who ? who : "l2", lane, "\n");
    else
        std::fprintf(stderr, "fnx: %s: hit lane: %s%s", who ? who : "l2", lane, "\n");
    return got;
}

// FNX_L2_DIRECT_LOAD's first half, run by model.cpp while the model is still on disk. Everything here is what
// setup() does, done earlier and from the model file's sizes instead of from the cards' expert caches (which do not
// exist yet at that point in the load). It never throws and never stops a load: a plan that cannot be made leaves
// `asked` set, `ok` clear and a reason, and the loader pins the host RAM it has always pinned.
void preplan(Model& m, const std::vector<std::vector<char>>& resident, const std::vector<double>& score,
             const std::vector<std::pair<size_t, size_t>>& layer_exp_sizes) {
    PrePlan& pp = preplan_mutable();
    if (pp.asked) return;   // one plan per process: the loader and setup() read this answer, neither re-asks it

    // The four things that have to hold: the knob on, a spare card named, the tier carrying decode, and the prompt
    // path wanting it too (1 streams, 2 answers for its arena only). A malformed knob throws; the answer is then
    // simply "not asked", and setup() - which reads the same variables - prints the one line it has always printed.
    long long pf = 1, stage_mib = 320, fill_mib = 0;
    double cap_env = 8.0, reserve = 2.0;
    try {
        pf = pf_knob();
        pp.asked = direct_load_on() != 0 && requested_device() >= 0 && env_int("FNX_L2_DEC", 1) != 0 && (pf == 1 || pf == 2);
        if (!pp.asked) return;
        stage_mib = env_int("FNX_L2_PF_STAGE_MIB", 320);
        fill_mib = env_int("FNX_L2_FILL_MIB", 0);
        cap_env = env_num("FNX_L2_GIB", 8.0);
        // Step 8z M3 review 4: "auto" is a word, not a number, so it may not reach env_num (which would throw here and
        // turn the tier off for a boot that only asked the formula). fnx::l2res reads the three states and throws for
        // anything that is neither the word nor a number, which is the same exit this catch already gives.
        reserve = fnx::l2res::named_gib();
    } catch (const std::exception&) {
        pp.asked = false;
        return;
    }

    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) prev = 0;
    auto back = [&] { cudaSetDevice(prev); };
    auto nope = [&](const std::string& text) {
        pp.ok = false;
        pp.why = text;
        if (pp.arena) {
            banks::free_arena(pp.arena);   // a banked arena gives back its range too; a plain one is one cudaFree
        }
        pp.arena_bytes = 0;
        back();
    };

    pp.dev = (int) requested_device();
    for (int t = 0; t < NCARD; ++t) pp.card_dev.push_back(m.cards[(size_t) t].dev);
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess) return nope("cudaGetDeviceCount failed");
    if (pp.dev >= ndev)
        return nope("CUDA_VISIBLE_DEVICES names " + std::to_string(ndev) + " devices, FNX_L2_GPU=" + std::to_string(pp.dev));
    for (int t = 0; t < NCARD; ++t)
        if (m.cards[(size_t) t].dev == pp.dev)
            return nope("device " + std::to_string(pp.dev) + " is already tensor-parallel card " + std::to_string(t));
    if (cudaSetDevice(pp.dev) != cudaSuccess) return nope("cudaSetDevice(" + std::to_string(pp.dev) + ") failed");
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, pp.dev) != cudaSuccess) return nope("cudaGetDeviceProperties failed");
    pp.name = prop.name;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return nope("cudaMemGetInfo failed");
    pp.free_gib = (double) free_b / GIB;
    pp.total_gib = (double) total_b / GIB;
    // Step 8z M3 column 4: the reservation is one formula on one card (src/l2_reserve.hpp), not the 2.0 GiB default
    // this file read and l2_pf.cu:613 then overrode with a hardcoded 2.0. The preplan and setup() must not disagree,
    // so both ask the same function with the same three inputs; setup() prints the one line. resolve() is the
    // three-state half of that: classic keeps the number it was given (2.0 when nobody said anything), "auto" and
    // every zero boot ask the card, the external floor and the 10 % share.
    reserve = fnx::l2res::resolve(reserve, pp.total_gib, fnx::l2res::external_gib());
    pp.reserve_gib = reserve;
    const double budget = tpopt::expert_budget_gib(pp.total_gib, pp.free_gib, reserve);   // the same rule as setup()'s
    // Step 8z M3b: what is left AFTER this tier's own later asks land. The plan is read by the loader before setup(),
    // so the envelope has to be cut here too or a direct load pays the reservation twice.
    const double envelope = tier_envelope(pp.total_gib, pp.free_gib, reserve, budget, m, true);
    const double cap_env2 = cap_env < budget ? cap_env : budget;
    pp.cap_gib = cap_env2 < envelope ? cap_env2 : envelope;
    char held[96] = "";
    if (envelope < budget - 1e-9)
        std::snprintf(held, sizeof held, ", and this tier's own later asks held %.2f of it back", budget - envelope);
    char num[200] = "";
    std::snprintf(num, sizeof num, "only %.2f GiB to spend on it (free %.2f, total %.2f, reserve %.2f%s)", budget, pp.free_gib,
                  pp.total_gib, reserve, held);
    if (pp.cap_gib < 2.0) return nope(num);

    // One card's slice of one expert of one layer, worked out from the file: the same pools the loader is about to
    // build (equal sizes, pooled in first-seen layer order) and the same offsets l2_dec indexes with. A plan on any
    // other numbers would put a card's slice at the wrong address, so a card whose geometry does not come out is a
    // plan off, not a plan to guess at.
    int pool_of[NCARD][NL];
    int n_pools[NCARD] = {};
    int s0[NCARD][EC_POOLS];
    int n_cnt[NCARD][EC_POOLS];
    size_t dn_off[NCARD][EC_POOLS];
    size_t slot_bytes[NCARD][EC_POOLS];
    for (int t = 0; t < NCARD; ++t) {
        const CardW& cw = m.cards[(size_t) t];
        const size_t ff_slice = (size_t) (cw.ff1 - cw.ff0);
        for (int p = 0; p < EC_POOLS; ++p) { s0[t][p] = 0; n_cnt[t][p] = 0; dn_off[t][p] = 0; slot_bytes[t][p] = 0; }
        if (!ec_pool_geometry(resident, ff_slice, layer_exp_sizes, pool_of[t], n_pools[t], s0[t], n_cnt[t], dn_off[t],
                              slot_bytes[t]))
            return nope("card " + std::to_string(t) + " has more expert sizes than " + std::to_string(EC_POOLS) + " pools");
        for (int p = 0; p < n_pools[t]; ++p)
            if (slot_bytes[t][p] <= dn_off[t][p]) return nope("card " + std::to_string(t) + " has an expert with no down slice");
    }
    pp.need_l.assign((size_t) NL, 0);
    pp.pre.assign((size_t) NL * NCARD, 0);
    for (int l = 0; l < NL; ++l) {
        size_t sum = 0;
        for (int t = 0; t < NCARD; ++t) {
            pp.pre[(size_t) l * NCARD + (size_t) t] = sum;   // the cards' slices of one expert, side by side
            sum += slot_bytes[t][pool_of[t][l]];
        }
        pp.need_l[(size_t) l] = sum;
    }

    // What may be placed is what the residency plan left out of VRAM: the same population FNX_L2_DROP_HOST would have
    // freed later, and the only one whose weight the loader reads at all. Hottest first, exactly as setup() orders
    // them, so the arena ends up holding the experts a normal load would have put on it.
    const size_t nidx = (size_t) NL * NEXP;
    std::vector<std::pair<double, int>> hot;
    for (int l = 0; l < NL; ++l)
        for (int e = 0; e < NEXP; ++e) {
            if (resident[(size_t) l][(size_t) e]) continue;
            const size_t i = (size_t) l * NEXP + (size_t) e;
            hot.push_back({score.size() == nidx ? score[i] : 0.0, (int) i});
        }
    std::stable_sort(hot.begin(), hot.end(), [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
        return a.first > b.first;
    });
    if (hot.empty()) return nope("every expert of this model is planned for VRAM (nothing to place)");

    // FNX_L2_PF=2 leaves the streamed slots unreserved - that is the whole reason it exists on a narrow-link tier:
    // the slots they would have taken go to the arena instead. Otherwise the split is setup()'s, from the same
    // numbers, so an arena the loader filled is the same size as one filled here.
    double arena_gib = pp.cap_gib;
    if (pf != 2 && pf_stream_knob() && stage_mib >= 0) {
        std::vector<size_t> per_layer((size_t) NL, 0);
        for (const std::pair<double, int>& hnd : hot)
            per_layer[(size_t) ((size_t) hnd.second / (size_t) NEXP)] += pp.need_l[(size_t) ((size_t) hnd.second / (size_t) NEXP)];
        pp.stage_bytes = stage_envelope(envelope, pp.cap_gib, per_layer, stage_mib, arena_gib);
    }

    // half the ask until the card takes it, exactly as setup() halves: a desktop that grew into the free memory costs
    // the tier, never the run.
    size_t want = (size_t) (arena_gib * GIB);
    {
        std::string rwhy;
        if (!banks::reserve(&pp.arena, &want, pp.dev, rwhy))
            return nope(rwhy.empty() ? "no allocation of 2 GiB or more fits on it (free " +
                                            std::to_string((long long) pp.free_gib) + " GiB)"
                                     : rwhy);
        if (!rwhy.empty())
            std::fprintf(stderr, "fnx: l2: card %d FNX_L2_BANK_MIB: %s\n", pp.dev, rwhy.c_str());
    }
    pp.arena_bytes = want;
    pp.gib = (double) want / GIB;

    pp.at.assign(nidx, -1);
    pp.dir.assign(nidx, 0);
    const size_t fill_limit = fill_mib > 0 ? (size_t) fill_mib * MIB : ~(size_t) 0;
    size_t at_b = 0;
    for (const std::pair<double, int>& hnd : hot) {
        const size_t i = (size_t) hnd.second;
        const size_t need = pp.need_l[i / (size_t) NEXP];
        if (at_b + need > pp.arena_bytes || at_b >= fill_limit) {
            ++pp.skipped;
            continue;
        }
        pp.at[i] = (long long) at_b;
        pp.dir[i] = 1;
        at_b += need;
        pp.used += need;
        ++pp.experts;
    }
    if (!pp.experts) return nope("its arena of " + std::to_string((long long) (pp.gib * 100) / 100.0) + " GiB holds no whole expert");
    pp.direct_experts = pp.experts;
    pp.direct_bytes = pp.used;
    pp.sec.assign(NCARD, 0.0);
    pp.copied.assign(NCARD, 0);
    pp.ok = true;
    back();
}

void setup(Model& m) {
    Ctx& c = shared();
    const long long req = requested_device();
    if (req < 0) return;   // off, and no word printed: a run without the tier logs what it logged before
    c.dev = (int) req;
    // FNX_ZERO_BOOT: the tier comes up as address space only. The arena, its banks and every table keep the shape and
    // the addresses they have always had; the expert bytes that used to fill the arena's first rows stay in the file
    // until the expert that needs them first fires. Off, none of this is read. (src/zero_boot.hpp)
    const bool zb = fnx::zero_boot();
    // The loadtrace ruler for this function: t_all is its whole span, t_part the moment the last phase line ended.
    const double t_all = fnx::load_ms();
    double t_part = t_all;
    // a malformed setting is the operator's mistake, not a reason to lose the run: say which variable and stay off
    double cap_env = 8.0, reserve = 2.0;
    long long fill_mib = 0;
    bool want_test = true;
    bool pf_on = true, pf_stream = true;
    long long pf_floor_mib = 320;
    try {
        cap_env = env_num("FNX_L2_GIB", 8.0);
        reserve = fnx::l2res::named_gib();   // three states, not one number: see the preplan above and src/l2_reserve.hpp
        fill_mib = env_int("FNX_L2_FILL_MIB", 0);
        want_test = env_int("FNX_L2_SELFTEST", 1) != 0;
        // M2b-1's streaming ask, read here as well as in l2_pf.cu: this file decides how much of the envelope the
        // streamed slots get, and l2_pf may only spend what is left. Two readers of one knob must not disagree, so
        // the defaults are the same numbers; a malformed value still turns the tier off with the one line below.
        // FNX_L2_PF=2 (resident only) reads through the same helper l2_pf.cu uses, so the two of them can never
        // disagree about whether the streamed slots exist.
        pf_on = pf_knob() != 0;
        pf_stream = pf_stream_knob();
        pf_floor_mib = env_int("FNX_L2_PF_STAGE_MIB", 320);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "fnx: l2: card %d off: %s\n", c.dev, e.what());
        fnx::load_phase("l2: setup: the knobs read", t_part);
        fnx::load_phase("l2: setup: total (a malformed knob turned the tier off)", t_all);
        return;
    }

    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) prev = 0;
    auto back = [&] { cudaSetDevice(prev); };
    auto off = [&](const std::string& why) {
        c.ok = false;
        c.why = why;
        c.stage_bytes = 0;   // nothing was reserved: an off tier must not leave a slot ask behind for l2_pf to spend
        if (c.arena) {
            banks::free_arena(c.arena);
            c.bytes = 0;
        }
        fnx::load_phase("l2: setup: the phase the tier turned off in", t_part);
        fnx::load_phase("l2: setup: total (the tier turned off)", t_all);
        back();
        std::fprintf(stderr, "fnx: l2: card %d off: %s\n", c.dev, why.c_str());
    };

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess) return off("cudaGetDeviceCount failed");
    if (c.dev >= ndev) return off("CUDA_VISIBLE_DEVICES names " + std::to_string(ndev) + " devices, FNX_L2_GPU=" + std::to_string(c.dev));
    // the tensor-parallel cards' devs are visible ordinals (model.cpp:1545), so a collision means the launcher put the
    // same index in both places; the tier is refused rather than carved out of a working card
    for (int t = 0; t < NCARD; ++t)
        if (m.cards[(size_t) t].dev == c.dev)
            return off("device " + std::to_string(c.dev) + " is already tensor-parallel card " + std::to_string(t));
    if (cudaSetDevice(c.dev) != cudaSuccess) return off("cudaSetDevice(" + std::to_string(c.dev) + ") failed");
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, c.dev) != cudaSuccess) return off("cudaGetDeviceProperties failed");
    c.name = prop.name;
    c.major = prop.major;
    c.minor = prop.minor;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return off("cudaMemGetInfo failed");
    c.free_gib = (double) free_b / GIB;
    c.total_gib = (double) total_b / GIB;
    const double named_reserve = reserve;
    const double ext_reserve = fnx::l2res::external_gib();
    const bool classic_keeps = (named_reserve != fnx::l2res::kNoNumber) && !zb;
    reserve = fnx::l2res::resolve(named_reserve, c.total_gib, ext_reserve);
    // The Decision is asked for the ceiling and for which input won, and it is asked with the SAME three numbers
    // resolve() used -- a classic run keeps its number and is not overruled by a ceiling it never asked for, so the
    // warning below is silenced for it (the external floor is a zero-boot contract; classic never reads
    // FNX_L2_EXTERNAL_RESERVE_GIB anywhere else in this file).
    const fnx::l2res::Decision res_dec =
        fnx::l2res::decide(c.total_gib, ext_reserve, named_reserve == fnx::l2res::kNoNumber ? 0.0 : named_reserve);
    c.reserve_gib = reserve;
    std::fprintf(stderr, "%s\n", fnx::l2res::line(c.total_gib, ext_reserve, named_reserve).c_str());
    if (!classic_keeps && res_dec.external_over_ceiling)
        std::fprintf(stderr, "fnx: l2: reserve: warning: FNX_L2_EXTERNAL_RESERVE_GIB=%.2f GiB is over the ceiling this"
                             " %.1f GiB card can pay, so %.2f GiB is kept and whatever is holding that room may still"
                             " be told to fit\n",
                     ext_reserve, c.total_gib, reserve);
    fnx::load_phase("l2: setup: the tier's card opened (count, set, properties, free memory)", t_part);
    t_part = fnx::load_ms();

    // What one expert of this layer costs, all cards' slices together: the same sum the fill below walks, saved for
    // the dry-run of FNX_L2_DYN (docs/m3_plan.md sec.9.5), which has to size a re-lay without the arena in the way.
    // It is worked out here rather than after the candidate list because FNX_L2_DIRECT_LOAD needs it before that list
    // can exist at all: a direct arena expert has no host copy, so it is not in the list.
    c.expert_bytes.assign((size_t) NL, 0);
    for (int l = 0; l < NL; ++l) {
        size_t need = 0;
        for (int t = 0; t < NCARD; ++t) {
            const CardW& cw = m.cards[(size_t) t];
            const int p = cw.ec.pool_of[l];
            if (p >= 0 && p < EC_POOLS) need += cw.ec.slot_bytes[p];
        }
        c.expert_bytes[(size_t) l] = need;
    }
    fnx::load_phase("l2: setup: what one expert costs a layer (both cards' slices)", t_part);
    t_part = fnx::load_ms();

    // FNX_L2_DIRECT_LOAD: preplan() may already have budgeted this arena, and the loader may already have filled it,
    // before a byte of host RAM was page-locked. Take that over instead of budgeting a second one - the card's free
    // memory reads smaller now precisely because the arena is in it, so a plan made here would halve itself into
    // nothing, and a plan made here would also refuse a model whose host candidates the loader has already placed.
    // Everything below the takeover publishes the same tables a normal setup() would have, so l2_dec, l2_pf,
    // FNX_L2_DYN, FNX_L2_2Q and audit_tables cannot tell the two loads apart.
    {
        PrePlan& pp = preplan_mutable();
        bool take = pp.ok && pp.arena != nullptr && pp.dev == c.dev && pp.at.size() == (size_t) NL * NEXP &&
                    pp.card_dev.size() == (size_t) NCARD;
        for (int t = 0; take && t < NCARD; ++t)
            if (m.cards[(size_t) t].dev != pp.card_dev[(size_t) t]) take = false;
        if (pp.asked && pp.ok && !take) {
            std::fprintf(stderr, "fnx: l2: card %d FNX_L2_DIRECT_LOAD off: the tensor-parallel cards moved after the plan was made\n",
                         c.dev);
            banks::free_arena(pp.arena);
            pp.arena_bytes = 0;
            pp.ok = false;
        }
        // The takeover below is what publishes an arena the loader filled: with `take` true those rows are about to
        // become c.at / c.arena, so a plan that placed experts is the normal case here and not the failure. Asking
        // pp.direct_experts on its own stops every healthy direct load, which is the one thing this check must never do.
        if (!take) {
            // What the loader really wrote is pp.copied, not pp.direct_experts: a plan withdrawn before the loader
            // reached it - preplan_trim_from() empties one the moment a layer stops matching, and a loader that never
            // got a turn leaves the arena untouched - placed no bytes, so it orphaned nothing the tier has to answer.
            size_t placed = 0;
            for (size_t t = 0; t < pp.copied.size(); ++t) placed += pp.copied[(size_t) t];
            if (placed != 0) {
                // Out of order by construction: the loader writes only what a plan said, and the plan is only dropped
                // above while no card moved. Reaching this line means weights that live on no card and in no RAM, which
                // is the one thing the tier must never answer a router with, so the load stops here instead.
                back();
                throw std::runtime_error("fnx: l2: FNX_L2_DIRECT_LOAD wrote " + std::to_string(pp.direct_experts) +
                                         " experts (" + std::to_string(placed) + " bytes) onto a tier this run cannot "
                                         "take back");
            }
            // An off plan that still holds its allocation (a trim withdraws one without touching the card, and a loader
            // that never reached it leaves the arena exactly as cudaMalloc left it) would otherwise sit on the tier
            // while the normal fill below cudaMallocs a second one - up to a whole envelope stranded there.
            if (pp.arena) {
                banks::free_arena(pp.arena);
                pp.arena_bytes = 0;
            }
            pp.ok = false;
            pp.direct_experts = 0;
            pp.direct_bytes = 0;
        }
        if (pp.asked && !pp.ok)
            std::fprintf(stderr, "fnx: l2: card %d FNX_L2_DIRECT_LOAD off: %s\n", c.dev, pp.why.c_str());
        if (take) {
            for (int l = 0; l < NL; ++l)
                if (pp.need_l[(size_t) l] != c.expert_bytes[(size_t) l]) {
                    std::fprintf(stderr, "fnx: l2: card %d FNX_L2_DIRECT_LOAD: layer %d costs %zu bytes, the plan sized %zu\n",
                                 c.dev, l, c.expert_bytes[(size_t) l], pp.need_l[(size_t) l]);
                    break;
                }
            c.arena = pp.arena;
            pp.arena = nullptr;
            c.bytes = pp.arena_bytes;
            c.gib = pp.gib;
            c.cap_gib = pp.cap_gib;
            // the free / total / reserve the envelope was cut against, which is the number an operator reads beside
            // FNX_L2_RESERVE_GIB - reading it after the allocation would say the tier left more than it did
            c.free_gib = pp.free_gib;
            c.total_gib = pp.total_gib;
            c.reserve_gib = pp.reserve_gib;
            c.stage_bytes = pp.stage_bytes;   // 0 with FNX_L2_PF=2: the whole envelope went to the arena
            c.stream_off = !pf_stream;
            c.at = pp.at;
            c.hits.assign((size_t) NL * NEXP, 0);
            c.experts = pp.experts;
            c.skipped = pp.skipped;
            c.moved = pp.used;
            c.demote_room = c.bytes > c.moved ? c.bytes - c.moved : 0;
            c.direct = true;
            c.direct_experts = pp.direct_experts;
            c.direct_bytes = pp.direct_bytes;
            // An arena expert with no host original is exactly what FNX_L2_DROP_HOST spends, and `dropped` is what
            // every reader (cache_plan, prefill, the first tier, FNX_L2_DYN, FNX_L2_2Q) reads a null host pointer as:
            // "the tier answers this one", never "nobody holds this one".
            c.dropped = true;
            c.dropped_entry.assign((size_t) NL * NEXP, 0);
            for (size_t i = 0; i < c.at.size(); ++i)
                if (c.at[i] >= 0) c.dropped_entry[i] = 1;
            c.dropped_experts = c.experts;
            c.freed = pp.direct_bytes;   // page-locked RAM that never existed, reported where a hand-back would be
            double secs = 0.0;
            size_t copied = 0;
            for (size_t t = 0; t < pp.sec.size(); ++t) {
                secs += pp.sec[t];
                copied += pp.copied[t];
            }
            c.seconds = secs;
            c.h2d_pinned_gbs = copied && secs > 0.0 ? (double) copied / secs / 1e9 : 0.0;
            c.h2d_pageable_gbs = c.d2h_gbs = 0.0;   // no probes: the arena already holds weights, and they must stay
            c.selftest_ok = false;
            c.ok = true;
            std::fprintf(stderr,
                         "fnx: l2: card %d %s (sm_%d%d): arena %.2f GiB (free %.2f, reserve %.2f, cap %.2f), experts %d (%.2f GiB, %d left in "
                         "RAM) in %.2f s = %.2f GB/s H2D pinned, %.2f GB/s pageable probe, %.2f GB/s D2H, selftest %s (sum 0x%016llx)"
                         ", slots %zu MiB x2\n",
                         c.dev, c.name.c_str(), c.major, c.minor, c.gib, c.free_gib, c.reserve_gib, c.cap_gib, c.experts,
                         (double) c.moved / GIB, c.skipped, c.seconds, c.h2d_pinned_gbs, c.h2d_pageable_gbs, c.d2h_gbs, "skipped", 0ULL,
                         c.stage_bytes >> 20);
            std::fprintf(stderr,
                         "fnx: l2: card %d %s: FNX_L2_DIRECT_LOAD: %d experts (%.2f GiB) were written straight to the arena while the model "
                         "loaded, so they never had a page-locked original: %.2f GiB of host RAM was never pinned\n",
                         c.dev, c.name.c_str(), c.direct_experts, (double) c.direct_bytes / GIB, (double) c.direct_bytes / GIB);
            fnx::load_phase("l2: setup: the arena the loader filled taken over", t_part);
            fnx::load_phase("l2: setup: total (FNX_L2_DIRECT_LOAD took over, no fill here)", t_all);
            back();
            return;
        }
    }

    fnx::load_phase("l2: setup: the FNX_L2_DIRECT_LOAD plan read", t_part);
    t_part = fnx::load_ms();

    const double budget = tpopt::expert_budget_gib(c.total_gib, c.free_gib, reserve);   // the same rule as the cards, FNX_VRAM_PCT and all
    // Step 8z M3b: the arena and its streamed slots share the envelope AFTER this tier's own later asks are held back,
    // so "free minus the reservation" is still true when the last of them has landed (tier_envelope() above).
    const double envelope = tier_envelope(c.total_gib, c.free_gib, reserve, budget, m, true);
    const double cap_env2 = cap_env < budget ? cap_env : budget;
    c.cap_gib = cap_env2 < envelope ? cap_env2 : envelope;
    char held[96] = "";
    if (envelope < budget - 1e-9)
        std::snprintf(held, sizeof held, ", and this tier's own later asks held %.2f of it back", budget - envelope);
    char num[200] = "";
    std::snprintf(num, sizeof num, "only %.2f GiB to spend (free %.2f, total %.2f, reserve %.2f%s, FNX_VRAM_PCT %.0f%%)", budget,
                  c.free_gib, c.total_gib, reserve, held, tpopt::vram_fraction() * 100.0);
    if (c.cap_gib < 2.0) return off(num);
    fnx::load_phase("l2: setup: the envelope sized (budget and the FNX_L2_GIB cap)", t_part);
    t_part = fnx::load_ms();

    // the experts host RAM holds, hottest first (score is the profile's, model.cpp:1832-1840, and the cards left the
    // coldest of them there). An expert is a candidate when every card has a host copy of its slice: that is what
    // cpu_host_gu records (model.cpp:973 and :985), and it is the whole of it - one expert's weight is the sum of the
    // cards' slices, so a half-placed expert would be worth nothing.
    const size_t nidx = (size_t) NL * NEXP;
    c.at.assign(nidx, -1);
    c.hits.assign(nidx, 0);   // M3's slot counter: sized here so M2b never has to look at an empty vector
    std::vector<std::pair<double, int>> hot;
    for (int l = 0; l < NL; ++l)
        for (int e = 0; e < NEXP; ++e) {
            const size_t i = (size_t) l * NEXP + e;
            size_t tot = 0;
            for (int t = 0; t < NCARD; ++t) {
                const CardW& cw = m.cards[(size_t) t];
                const int p = cw.ec.pool_of[l];
                if (i >= cw.cpu_host_gu.size() || i >= cw.cpu_host_dn.size() || !cw.cpu_host_gu[i] || !cw.cpu_host_dn[i] || p < 0 ||
                    p >= EC_POOLS || cw.ec.slot_bytes[p] <= cw.ec.dn_off[p]) {
                    tot = 0;
                    break;
                }
                tot += cw.ec.slot_bytes[p];
            }
            if (!tot) continue;
            hot.push_back({m.score.size() == nidx ? m.score[i] : 0.0, (int) i});
        }
    std::stable_sort(hot.begin(), hot.end(), [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
        return a.first > b.first;
    });
    // A tier with nothing of the model in host RAM normally turns itself off. A zero boot is the exception the check
    // has to let through: on that path host RAM holds no expert on purpose, so an empty candidate list is the shape of
    // the boot and not a verdict. The arena, its banks and the tables are what the CUDA graphs were captured against,
    // and they are reserved below either way; the bytes arrive one expert at a time when an expert first fires.
    if (hot.empty() && !zb) return off("no expert of this model is in host RAM (nothing to place)");
    if (hot.empty())
        std::fprintf(stderr, "fnx: l2: card %d comes up with no expert placed: the arena, its banks and the tables are "
                             "kept, and the bytes follow the first expert that fires\n", c.dev);
    fnx::load_phase("l2: setup: the host experts listed and sorted", t_part);
    t_part = fnx::load_ms();

    // M2b-1's streamed slots are reserved here, before the arena asks for a byte: arena + slots x2 share one envelope,
    // and the envelope is `budget` - the number expert_budget_gib() already holds FNX_L2_RESERVE_GIB back of, so the
    // desktop's reserve can never be what the tier ends up eating. What one layer has to stream is the share of its
    // experts the arena will not hold, and that share depends on the arena, so the two sizes are settled together:
    // each round a bigger slot shrinks the arena, which needs a bigger slot, and six rounds is where it lands.
    double arena_gib = c.cap_gib;
    if (pf_on && pf_stream && pf_floor_mib >= 0) {
        std::vector<size_t> per_layer((size_t) NL, 0);
        if (zb) {
            // Nothing is placed, so every expert of every layer is a row the stream may have to carry. What one costs
            // is c.expert_bytes, which is summed above without ever looking at a host copy - the same sum the loop
            // below would reach from the candidate list, which on this path is empty.
            for (int l = 0; l < NL; ++l) per_layer[(size_t) l] = (size_t) NEXP * c.expert_bytes[(size_t) l];
        } else {
            for (const std::pair<double, int>& hnd : hot) {
                const int l = (int) ((size_t) hnd.second / (size_t) NEXP);
                size_t need = 0;
                for (int t = 0; t < NCARD; ++t) need += m.cards[(size_t) t].ec.slot_bytes[m.cards[(size_t) t].ec.pool_of[l]];
                per_layer[(size_t) l] += need;
            }
        }
        c.stage_bytes = stage_envelope(envelope, c.cap_gib, per_layer, pf_floor_mib, arena_gib);
    }
    // and what the startup line plus the prompt path read together: with FNX_L2_PF=2 nothing was reserved to stream,
    // so the tier answers for the experts its arena holds and for nothing else
    c.stream_off = !pf_stream;
    fnx::load_phase("l2: setup: the streamed slots' envelope settled (l2_pf's ask)", t_part);
    t_part = fnx::load_ms();

    // half the ask until the card takes it: a desktop that grew into the free memory costs the tier, never the run
    size_t want = (size_t) (arena_gib * GIB);   // cap_env, less the streamed slots reserved just above
    {
        std::string rwhy;
        if (!banks::reserve(&c.arena, &want, c.dev, rwhy))
            return off(rwhy.empty() ? "no allocation of 2 GiB or more fits on it (free " +
                                         std::to_string((long long) c.free_gib) + " GiB)"
                                    : rwhy);
        if (!rwhy.empty())
            std::fprintf(stderr, "fnx: l2: card %d FNX_L2_BANK_MIB: %s\n", c.dev, rwhy.c_str());
    }
    c.bytes = want;
    c.gib = (double) want / GIB;
    fnx::load_phase("l2: setup: the arena reserved (banks, address space and mapping)", t_part);
    t_part = fnx::load_ms();

    // the probes go first, while the arena is still empty and nothing of it is needed
    {
        std::vector<char> page(PROBE_PAGE_BYTES, 0);
        const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        if (cudaMemcpy(c.arena, page.data(), PROBE_PAGE_BYTES, cudaMemcpyHostToDevice) == cudaSuccess)
            c.h2d_pageable_gbs = PROBE_PAGE_BYTES / seconds_since(t0) / 1e9;
        char* pinned = nullptr;
        if (cudaHostAlloc((void**) &pinned, PROBE_D2H_BYTES, cudaHostAllocDefault) == cudaSuccess && pinned) {
            const std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
            if (cudaMemcpy(pinned, c.arena, PROBE_D2H_BYTES, cudaMemcpyDeviceToHost) == cudaSuccess)
                c.d2h_gbs = PROBE_D2H_BYTES / seconds_since(t1) / 1e9;
            cudaFreeHost(pinned);
        }
    }
    fnx::load_phase("l2: setup: the bandwidth probes (pageable H2D, a pinned block, D2H)", t_part);
    t_part = fnx::load_ms();

    std::vector<Piece> pieces;
    size_t at_b = 0;
    const size_t fill_limit = fill_mib > 0 ? (size_t) fill_mib * MIB : ~(size_t) 0;
    for (const std::pair<double, int>& hnd : hot) {
        const size_t i = (size_t) hnd.second;
        const int l = (int) (i / (size_t) NEXP);
        // A zero boot lists no pieces, so at stays -1 for every expert (the tier holds nothing), the arena stays
        // unwritten, and the reserved row each expert will land in is handed out by the refill paths that already own
        // it. The byte count this loop would carry (c.experts, at_b) is what drop_host() below reads as "resident", so
        // leaving it at zero is also what makes the page-locked hand-back a no-op instead of a 10 s round trip.
        if (zb) continue;
        size_t need = 0;
        for (int t = 0; t < NCARD; ++t) need += m.cards[(size_t) t].ec.slot_bytes[m.cards[(size_t) t].ec.pool_of[l]];
        if (at_b + need > c.bytes || at_b >= fill_limit) {
            ++c.skipped;
            continue;
        }
        c.at[i] = (long long) at_b;   // the cards' slices of one expert next to each other: one launch can read the whole expert
        for (int t = 0; t < NCARD; ++t) {
            const CardW& cw = m.cards[(size_t) t];
            const int p = cw.ec.pool_of[l];
            const size_t gs = cw.ec.dn_off[p], ds = cw.ec.slot_bytes[p] - gs;
            if (cw.cpu_host_dn[i] == cw.cpu_host_gu[i] + gs) pieces.push_back({cw.cpu_host_gu[i], gs + ds});
            else {
                pieces.push_back({cw.cpu_host_gu[i], gs});
                pieces.push_back({cw.cpu_host_dn[i], ds});
            }
        }
        at_b += need;
        ++c.experts;
    }
    // A tier with no resident expert is normally a tier that cannot answer, and turns itself off. A zero boot is the
    // one case where it is the point: the address space, the banks and the tables are what the graphs were captured
    // against, and the bytes follow later, one expert at a time.
    if (!c.experts && !zb) return off("its arena of " + std::to_string((long long) (c.gib * 100) / 100.0) + " GiB holds no whole expert");
    fnx::load_phase("l2: setup: the pieces to copy listed", t_part);
    t_part = fnx::load_ms();

    const std::chrono::steady_clock::time_point t_fill = std::chrono::steady_clock::now();
    size_t cursor = 0;
    bool copy_ok = true;
    for (const Piece& pc : pieces) {
        if (cudaMemcpy(c.arena + cursor, pc.src, pc.len, cudaMemcpyHostToDevice) != cudaSuccess) {
            copy_ok = false;
            break;
        }
        cursor += pc.len;
    }
    c.seconds = seconds_since(t_fill);
    fnx::load_phase("l2: setup: the arena filled from the page-locked copies", t_part);
    t_part = fnx::load_ms();
    c.moved = cursor;
    c.demote_room = c.bytes > c.moved ? c.bytes - c.moved : 0;   // the M3 demotion target: 0 when the arena came out full
    if (!copy_ok) return off("the host -> card copy failed after " + std::to_string(cursor >> 20) + " MiB");
    c.h2d_pinned_gbs = c.seconds > 0 ? (double) c.moved / c.seconds / 1e9 : 0;   // this fill is the pinned H2D measurement

    unsigned long long hsum = 0, hxor = 0;
    // Nothing to fold on either side when the arena came up empty: an empty list and an empty range answer with the
    // same pair, and a launch over zero segments would fail the launch rather than the check.
    if (want_test && !pieces.empty()) {
        // The ruler's four cuts inside the selftest, because one line for the whole of it hid which half of the tier
        // the load was paying for. The host fold reads the page-locked copies once more and prints its bytes with the
        // span, so it can be read against the pinned host -> card number a few lines below: a fold at a fraction of
        // that copy is where the seconds went. The three card lines say how much of it the card itself asked for.
        host_fold(pieces, hsum, hxor);
        fnx::load_rate("l2: setup: the selftest's host fold (the page-locked copies read once)", t_part, c.moved);
        t_part = fnx::load_ms();
        std::vector<Seg> segs(pieces.size());
        size_t cur = 0;
        for (size_t k = 0; k < pieces.size(); ++k) {
            segs[k] = {(unsigned long long) cur, (unsigned long long) pieces[k].len};
            cur += pieces[k].len;
        }
        Seg* dsegs = nullptr;
        unsigned long long* dout = nullptr;
        bool ok = cudaMalloc((void**) &dsegs, segs.size() * sizeof(Seg)) == cudaSuccess && cudaMalloc((void**) &dout, 2 * sizeof(unsigned long long)) == cudaSuccess;
        if (ok)
            ok = cudaMemcpy(dsegs, segs.data(), segs.size() * sizeof(Seg), cudaMemcpyHostToDevice) == cudaSuccess &&
                 cudaMemset(dout, 0, 2 * sizeof(unsigned long long)) == cudaSuccess;
        fnx::load_phase("l2: setup: the selftest's segment table built and put on the card", t_part);
        t_part = fnx::load_ms();
        if (ok) {
            const int grid = (int) std::min<size_t>(1024, segs.size());
            k_fold_one<<<grid, 256>>>(c.arena, dsegs, (int) segs.size(), dout);
            ok = cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess;
        }
        fnx::load_phase("l2: setup: the selftest's device fold run and waited for", t_part);
        t_part = fnx::load_ms();
        unsigned long long g[2] = {0, 0};
        if (ok) ok = cudaMemcpy(g, dout, sizeof g, cudaMemcpyDeviceToHost) == cudaSuccess;
        if (dsegs) cudaFree(dsegs);
        if (dout) cudaFree(dout);
        c.selftest_ok = ok && g[0] == hsum && g[1] == hxor;
        fnx::load_phase("l2: setup: the selftest's pair read back and the blocks freed", t_part);
        t_part = fnx::load_ms();
    }
    if (want_test && pieces.empty()) c.selftest_ok = true;
    fnx::load_phase("l2: setup: the selftest (host fold, device fold, compare)", t_part);
    t_part = fnx::load_ms();

    c.ok = !want_test || c.selftest_ok;
    std::fprintf(stderr,
                 "fnx: l2: card %d %s (sm_%d%d): arena %.2f GiB (free %.2f, reserve %.2f, cap %.2f), experts %d (%.2f GiB, %d left in "
                 "RAM) in %.2f s = %.2f GB/s H2D pinned, %.2f GB/s pageable probe, %.2f GB/s D2H, selftest %s (sum 0x%016llx)"
                 ", slots %zu MiB x2\n",
                 c.dev, c.name.c_str(), c.major, c.minor, c.gib, c.free_gib, c.reserve_gib, c.cap_gib, c.experts, (double) c.moved / GIB,
                 c.skipped, c.seconds, c.h2d_pinned_gbs, c.h2d_pageable_gbs, c.d2h_gbs, want_test ? (c.selftest_ok ? "ok" : "FAILED") : "skipped",
                 hsum, c.stage_bytes >> 20);
    fnx::load_phase("l2: setup: total", t_all);
    back();
}

// FNX_L2_DROP_HOST: for the experts the arena holds, the page-locked original in RAM buys nothing once both the
// prompt path and decode ask the tier for them. Give those copies back and the same bytes go to the table lock
// (MLOCK), whose misses are what a long decode round waits on. Safety comes from the tier then being the only place
// these experts live, which every reader has to agree with:
//   - decode: the router sends a pick that missed the first tier to the tier's box (moe.cuh:276-312), and only an
//     expert with a slot of its own stays in this card's jobs, so no Turing kernel is handed one;
//   - a long prompt: the same plan gives the tier these experts, and the cards read the host copy of an expert only
//     where the tier left it to them (prefill.cu:1513-1550);
//   - a short prompt: prefill.cu asks the tier for the resident ones alone (l2_pf::plan with stream=false);
//   - a first-tier promotion: cache_plan skips an expert whose host original is gone (moe.cuh:87), so k_cache_copy
//     never reads a null;
//   - and l2_dec's retire() (l2_dec.cu:106) stays the one way an expert can go missing after this, which is the
//     hole an expert outside the first tier was always allowed to be (the host worker answers 0 for it).
// Value 1 hands back an arena expert that has no first-tier slot of its own. Value 2 also hands back the ones that
// do keep a slot: their RAM copy is only the landing place for a demotion, and after a demotion the tier answers
// them (the router sends a pick with no slot there), while cache_plan cannot promote them again. The arena is
// about a fifth of the experts, so 2 buys several GiB more of MLOCK - at the price of one more of these agreements.
// Two rounds: the first only reads the tables and checks the layout, so a card that does not match costs nothing.
// The second walks the layers and, one layer at a time, reserves that layer's smaller block, moves the survivors
// into it, republishes that layer's table rows and only then lets the old block go. One layer at a time is the
// point: the peak is the old grid plus a single layer (about 0.23 GiB a card), where reserving every smaller block
// up front asked for the whole new grid (21.66 GiB) on top of what was still locked, and that pushed the page
// cache out and set off the kernel's out-of-memory killer. The layout check is the rest of the safety - the copy
// and the free both assume model.cpp's block [entry 0 | entry 1 | ...] of exp_b bytes per layer, mapped as one
// device pointer per block.
void drop_host(Model& m)
{
    Ctx& c = shared();
    const int what = env_int("FNX_L2_DROP_HOST", 0);
    if (what == 0) return;
    const bool also_slot = what >= 2;
    const size_t nidx = (size_t) NL * NEXP;

    const char* why = nullptr;
    char detail[192] = {};
    if (!c.ok || !c.arena || c.experts <= 0 || c.at.size() != nidx) {
        std::snprintf(detail, sizeof(detail),
                      "the tier's arena is not what this expects (ok %d, arena %s, experts %d, at %zu entries of %zu)",
                      (int) c.ok, c.arena ? "set" : "null", c.experts, c.at.size(), nidx);
        why = detail;
    }
    else if (m.arena) why = "FNX_ARENA lends these very slots to K/V";
    else if (!pf::use()) why = "the prompt path is not on the tier (FNX_L2_PF=0)";
    else if (!dec_maps()) why = "decode is not on the tier (FNX_CPU_MOE=0 / FNX_L2_DEC=0)";
    else {
        const int dcap = dec::cap();
        if (dcap != 0 && dcap < MAXT * TOPK) why = "FNX_L2_DEC_MAX caps the tier below a whole window";
        for (int card = 0; card < NCARD && !why; ++card) {
            const CardW& cw = m.cards[card];
            // two widths here, and mixing them up turns the gate off for every run: ec_owner0 is one entry per VRAM
            // slot (model.cpp:372 sets n_slots to owner.size(), :399 hands that vector over), while the tables this
            // function walks are one entry per expert. Say which array fell short, and with how many rows.
            const char* bad = nullptr;
            long long have = 0, want = (long long) nidx;
            if (cw.ec.n_slots <= 0) { bad = "ec.n_slots"; have = cw.ec.n_slots; want = 1; }
            else if (cw.ec_owner0.size() != (size_t) cw.ec.n_slots) {
                bad = "ec_owner0"; have = (long long) cw.ec_owner0.size(); want = cw.ec.n_slots;
            } else if (cw.ec_slot0.size() != nidx) { bad = "ec_slot0"; have = (long long) cw.ec_slot0.size(); }
            else if (cw.ec_host_gu.size() != nidx) { bad = "ec_host_gu"; have = (long long) cw.ec_host_gu.size(); }
            else if (cw.ec_host_dn.size() != nidx) { bad = "ec_host_dn"; have = (long long) cw.ec_host_dn.size(); }
            else if (cw.cpu_host_gu.size() != nidx) { bad = "cpu_host_gu"; have = (long long) cw.cpu_host_gu.size(); }
            else if (cw.cpu_host_dn.size() != nidx) { bad = "cpu_host_dn"; have = (long long) cw.cpu_host_dn.size(); }
            else if (!cw.ec.ep_gu || !cw.ec.ep_dn || !cw.ec.host_gu || !cw.ec.host_dn) {
                bad = "ec.ep_gu / ep_dn / host_gu / host_dn"; have = 0;
            }
            if (bad) {
                std::snprintf(detail, sizeof(detail), "card %d reads %s with %lld rows where this expects %lld",
                              card, bad, have, want);
                why = detail;
            }
        }
    }
    if (why) {
        std::fprintf(stderr, "fnx: l2: drop: off: %s\n", why);
        return;
    }

    struct Card {
        bool ok = false, wrote = false;
        std::vector<char*> old_h, new_h;                   // per layer: the block, and the smaller one after it
        std::vector<size_t> exp_b, seen, keep;
        std::vector<unsigned char> gone;                   // [NL * NEXP]: this card gives this expert back
        std::vector<const char*> ogu, o_dn, ohu, ohd;      // what its tables said, read back
        std::vector<int> slot_h;                           // [NL * NEXP]: the seat each expert holds, off the card
        std::vector<const char*> old_dev;                  // per layer: the device name of the block being given back
        std::vector<size_t> dead_b;                        // per layer: how far into that block the tables may point
        std::vector<const char*> dead_base;                // the blocks this card really freed, for the table guard
        std::vector<size_t> dead_len;
        int stopped = -1;                                  // the first layer this card could not move
        size_t freed = 0;
    };
    Card cd[NCARD];
    for (int card = 0; card < NCARD; ++card) {
        Card& p = cd[card];
        p.old_h.assign(NL, nullptr);
        p.new_h.assign(NL, nullptr);
        p.exp_b.assign(NL, 0);
        p.seen.assign(NL, 0);
        p.keep.assign(NL, 0);
        p.gone.assign(nidx, 0);
        p.slot_h.assign(nidx, -1);
        p.old_dev.assign(NL, nullptr);
        p.dead_b.assign(NL, 0);
    }
    const auto t0 = std::chrono::steady_clock::now();

    // round 1: read the tables, check the layout, and remember which block each layer would replace. Nothing is
    // reserved and nothing is published here, so a card that fails here costs nothing
    std::thread th[NCARD];
    for (int card = 0; card < NCARD; ++card)
        th[card] = std::thread([&, card] {
            Card& p = cd[card];
            CardW& cw = m.cards[card];
            p.ogu.assign(nidx, nullptr);
            p.o_dn.assign(nidx, nullptr);
            p.ohu.assign(nidx, nullptr);
            p.ohd.assign(nidx, nullptr);
            if (cudaSetDevice(cw.dev) != cudaSuccess) return;
            if (cudaDeviceSynchronize() != cudaSuccess) return;  // the engine is between builds: nothing is in flight
            if (cudaMemcpy(p.ogu.data(), cw.ec.ep_gu, nidx * sizeof(void*), cudaMemcpyDeviceToHost) != cudaSuccess) return;
            if (cudaMemcpy(p.o_dn.data(), cw.ec.ep_dn, nidx * sizeof(void*), cudaMemcpyDeviceToHost) != cudaSuccess) return;
            if (cudaMemcpy(p.ohu.data(), cw.ec.host_gu, nidx * sizeof(void*), cudaMemcpyDeviceToHost) != cudaSuccess) return;
            if (cudaMemcpy(p.ohd.data(), cw.ec.host_dn, nidx * sizeof(void*), cudaMemcpyDeviceToHost) != cudaSuccess) return;
            // Which seat each expert holds, asked of the card and not of the host mirror: round 2 may have to name a
            // seat's row in a table whose alias is about to die, and a mirror that is one window old answers "no
            // seat" for an expert the card has promoted since. Best effort on purpose - the mirror is a sound enough
            // answer when the card cannot give one, and a read that fails here must not turn the whole drop off.
            p.slot_h.assign(cw.ec_slot0.begin(), cw.ec_slot0.end());
            std::vector<int> live_slot(nidx, -1);
            if (cudaMemcpy(live_slot.data(), cw.ec.slot_of, nidx * sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess)
                p.slot_h.swap(live_slot);
            else
                (void) cudaGetLastError();
            for (int l = 0; l < NL; ++l) {
                const size_t gs = cw.L[l].gu_e_stride, ds = cw.L[l].down_e_stride;
                if (gs == 0 || ds == 0) return;
                const size_t eb = gs + ds;
                // plan() only takes a layer's experts when both cards describe the layer's pool (l2_pf.cu:796-806).
                // Without that the layer keeps every expert on the cards, and an expert whose RAM went back would be
                // read from a null table entry - so a layer the tier cannot take gives nothing back either.
                for (int t = 0; t < NCARD; ++t) {
                    const CardW& ow = m.cards[(size_t) t];
                    const int pp = ow.ec.pool_of[l];
                    if (pp < 0 || pp >= EC_POOLS || ow.ec.slot_bytes[pp] <= ow.ec.dn_off[pp]) return;
                }
                char* ob = nullptr;
                char* mb = nullptr;
                size_t n_seen = 0, n_keep = 0, maxrk = 0;
                for (int e = 0; e < NEXP; ++e) {
                    const size_t i = (size_t) l * NEXP + e;
                    const char* hp = cw.cpu_host_gu[i];
                    if (!hp) {
                        // A slot's expert has no page-locked copy but does have VRAM, so it is nobody's problem.
                        // FNX_L2_DIRECT_LOAD is the other case: the loader wrote the arena row straight from the
                        // file and never page-locked an original, so nothing on this card can ever answer for it.
                        // setup()'s adopt path already called it dropped; this loop is what recomputes that answer
                        // (line 2599 rewrites the whole table), and dropping the flag here would leave prefill
                        // reading a null host copy for every expert the arena holds. Counting it in n_seen / n_keep
                        // instead would size the replacement block for a byte that is not in any block.
                        if (c.direct && i < c.at.size() && c.at[i] >= 0) p.gone[i] = 1;
                        continue;
                    }
                    if (!cw.cpu_host_dn[i]) return;
                    if (!ob) {
                        void* dm = nullptr;
                        if (cudaHostGetDevicePointer(&dm, (void*) hp, 0) != cudaSuccess) return;
                        ob = (char*) hp;
                        mb = (char*) dm;
                    }
                    const size_t off = (size_t)(hp - ob);
                    if (off % eb != 0) return;
                    const size_t rk = off / eb;
                    if (cw.cpu_host_dn[i] != hp + gs || p.ohu[i] != mb + rk * eb || p.ohd[i] != mb + rk * eb + gs) return;
                    ++n_seen;
                    if (rk > maxrk) maxrk = rk;   // the farthest row this block was ever allowed to name
                    // the arena holds it, so its RAM copy buys nothing; with value 2 that includes an expert that
                    // also holds a swap slot, whose RAM copy only ever caught a demotion (the tier answers it after)
                    if (c.at[i] >= 0 && (also_slot || cw.ec_slot0[i] < 0)) { p.gone[i] = 1; continue; }
                    ++n_keep;
                }
                p.exp_b[l] = eb;
                p.seen[l] = n_seen;
                p.keep[l] = n_keep;
                if (ob && n_keep < n_seen) {
                    // round 2 replaces this layer's block with a smaller one. Write down the address it is about to
                    // unmap and how wide it was: every alias inside those bytes dies with it, whoever wrote the alias
                    // and whether it ever matched the layer's host row, and both the republished tables and the
                    // table guard have to be able to say so.
                    p.old_h[l] = ob;
                    p.old_dev[l] = mb;
                    p.dead_b[l] = (maxrk + 1) * eb;
                }
            }
            p.ok = true;
        });
    for (int card = 0; card < NCARD; ++card) th[card].join();

    bool all = true;
    for (int card = 0; card < NCARD; ++card) all = all && cd[card].ok;
    if (!all) {
        // round 1 locked nothing and published nothing, so there is nothing to undo
        std::fprintf(stderr, "fnx: l2: drop: off: a card's host blocks are not the layout this expects\n");
        return;
    }

    // round 2, one layer at a time: reserve this layer's smaller block, move the survivors, republish this layer's
    // four table rows over the old ones, and only then let the old block go. Nothing on the host side of a card
    // (cpu_host_*, ec_host_*) moves before its rows have landed, so a layer this card stops at is still the layer
    // it was: old block alive, old table rows, old mirrors. The tables keep their base address, so model.cpp's
    // cached rows (model.cpp:414-415), every captured graph and both mirrors keep reading the same array.
    for (int card = 0; card < NCARD; ++card)
        th[card] = std::thread([&, card] {
            Card& p = cd[card];
            CardW& cw = m.cards[card];
            if (cudaSetDevice(cw.dev) != cudaSuccess) return;
            // one layer of the six tables, filled here and pushed with four copies; the last two rows are what this
            // card's own host side will hold, and they go in only once the first four have landed
            std::vector<const char*> row_gu(NEXP), row_dn(NEXP), row_hgu(NEXP), row_hdn(NEXP);
            std::vector<char*> row_cg(NEXP), row_cd(NEXP);
            // The seat a slot names, derived the way the swap kernels derive it (kernels.cu:1938) and the table
            // guard repeats it (l2_table_guard.hpp): a pool owns the half-open range [s0, s0 + n) of the slot
            // numbers, and row s starts (s - s0) * slot_bytes into it with dn_off before the down slice. This card's
            // pools only - a row of bytes belongs to one device, so another card's seat is not an address this card
            // can read. Null for an expert that holds no seat, and for a seat this card cannot place at all.
            const auto seat_row = [&](int l, long long slot, const char** out_gu, const char** out_dn) {
                *out_gu = nullptr;
                *out_dn = nullptr;
                if (slot < 0) return;
                const int own = (l >= 0 && l < NL) ? cw.ec.pool_of[l] : -1;
                for (int q = -1; q < EC_POOLS; ++q) {
                    const int pp = (q < 0) ? own : q;   // q < 0 tries this card's layer pool, q >= 0 every other one
                    if (pp < 0 || pp >= EC_POOLS || pp == own) continue;
                    if (!cw.ec.pool[pp] || cw.ec.n[pp] <= 0 || cw.ec.slot_bytes[pp] == 0) continue;
                    if (cw.ec.dn_off[pp] == 0 || cw.ec.dn_off[pp] >= cw.ec.slot_bytes[pp]) continue;
                    const long long first = cw.ec.s0[pp];
                    if (slot < first || slot >= first + cw.ec.n[pp]) continue;
                    const char* row = cw.ec.pool[pp] + (size_t) (slot - first) * cw.ec.slot_bytes[pp];
                    *out_gu = row;
                    *out_dn = row + cw.ec.dn_off[pp];
                    return;
                }
            };
            for (int l = 0; l < NL; ++l) {
                char* ob = p.old_h[l];
                if (!ob) continue;                                   // this layer has nothing to give back
                const size_t eb = p.exp_b[l], gs = cw.L[l].gu_e_stride, keep = p.keep[l];
                char* nh = nullptr;
                void* dm = nullptr;
                if (cudaHostAlloc((void**) &nh, keep * eb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
                    p.stopped = l;
                    break;
                }
                if (cudaHostGetDevicePointer(&dm, (void*) nh, 0) != cudaSuccess) {
                    cudaFreeHost(nh);                                // nothing points at it yet
                    p.stopped = l;
                    break;
                }
                size_t out = 0;
                for (int e = 0; e < NEXP; ++e) {
                    const size_t i = (size_t) l * NEXP + e;
                    row_gu[e] = p.ogu[i];
                    row_dn[e] = p.o_dn[i];
                    row_hgu[e] = p.ohu[i];
                    row_hdn[e] = p.ohd[i];
                    row_cg[e] = (char*) cw.cpu_host_gu[i];
                    row_cd[e] = (char*) cw.cpu_host_dn[i];
                    if (!cw.cpu_host_gu[i]) continue;                              // a slot's expert, or one with no copy
                    if (p.gone[i]) {
                        row_hgu[e] = row_hdn[e] = nullptr;
                        row_cg[e] = row_cd[e] = nullptr;
                        // A bank lease reads the host copy of a dropped row, never its device alias, and the alias is
                        // the old pinned block, which goes away as soon as these rows land: null means 'no tier, no
                        // in-place read' to moe.cuh. The old rule nulled such an alias only when it matched this
                        // layer's host row exactly, and only while a bank lease was already on - but a lease is what
                        // a demote turns on (l2_banks.cu:868), and the drop runs at load, so every dropped entry kept
                        // an address inside a block about to be cudaFreeHost'ed in the table the card reads in place.
                        // moe_expert() hands that table back with no null check at all (moe_w.cuh:9), and moe.cuh:364
                        // keeps the job on this card for every entry whose slot says >= 0: that is the Out Of Range
                        // Address both 2080 Ti take in the same second, and page-zero tests never see it coming.
                        // So ask the block, not the host row: anything inside the bytes being given back dies,
                        // whoever wrote it and whether it ever matched - and the pair moves as one, because half a
                        // row is the same fault with the other half's address.
                        const char* mb = p.old_dev[l];
                        const size_t span = p.dead_b[l];
                        const bool gu_dies = mb != nullptr && span != 0 && p.ogu[i] >= mb && p.ogu[i] < mb + span;
                        const bool dn_dies = mb != nullptr && span != 0 && p.o_dn[i] >= mb && p.o_dn[i] < mb + span;
                        if (gu_dies || dn_dies) {
                            const char* seat = nullptr;
                            const char* seat_dn = nullptr;
                            seat_row(l, (long long) p.slot_h[i], &seat, &seat_dn);
                            // An entry that still holds a seat must never be left naming page zero, so a seat that
                            // cannot be placed is left to the table guard rather than guessed at here.
                            if (seat != nullptr || p.slot_h[i] < 0) {
                                row_gu[e] = seat;
                                row_dn[e] = seat ? seat_dn : nullptr;
                            }
                        }
                        continue;
                    }
                    const size_t rk = (size_t)(cw.cpu_host_gu[i] - ob) / eb;
                    std::memcpy(nh + out * eb, ob + rk * eb, eb);
                    const char* mg = (const char*) dm + out * eb;
                    const char* md = mg + gs;
                    if (p.ogu[i] == p.ohu[i]) row_gu[e] = mg;        // it was read from RAM, so it follows the copy
                    if (p.o_dn[i] == p.ohd[i]) row_dn[e] = md;
                    row_hgu[e] = mg;
                    row_hdn[e] = md;
                    row_cg[e] = nh + out * eb;
                    row_cd[e] = nh + out * eb + gs;
                    ++out;
                }
                if (out != keep) {
                    cudaFreeHost(nh);
                    p.stopped = l;
                    break;
                }
                const auto push = [&](const void* from, void* into) {
                    return cudaMemcpy(into, from, NEXP * sizeof(void*), cudaMemcpyHostToDevice) == cudaSuccess;
                };
                bool pub = push(row_gu.data(), (void*) (cw.ec.ep_gu + (size_t) l * NEXP)) &&
                           push(row_dn.data(), (void*) (cw.ec.ep_dn + (size_t) l * NEXP)) &&
                           push(row_hgu.data(), (void*) (cw.ec.host_gu + (size_t) l * NEXP)) &&
                           push(row_hdn.data(), (void*) (cw.ec.host_dn + (size_t) l * NEXP));
                if (!pub) {
                    // the rows did not land, so the old block is still what the cards read. Keep both blocks: the
                    // survivors are already in the new one, and freeing the old would pull the table's target out
                    p.new_h[l] = nh;
                    p.stopped = l;
                    break;
                }
                // the layer reads the new block on both sides now: the mirrors first, then the old block may go
                for (int e = 0; e < NEXP; ++e) {
                    const size_t i = (size_t) l * NEXP + e;
                    cw.cpu_host_gu[i] = row_cg[e];
                    cw.cpu_host_dn[i] = row_cd[e];
                    cw.ec_host_gu[i] = row_hgu[e];
                    cw.ec_host_dn[i] = row_hdn[e];
                }
                cudaFreeHost(ob);
                p.old_h[l] = nullptr;
                p.new_h[l] = nh;
                p.freed += (p.seen[l] - keep) * eb;
                // Both names of the block, for as far as the tables were ever allowed to point into it. The guard
                // cannot prove an address dead without being told which bytes went back, and a freed block's address
                // is inside the one span drawn around the addresses these same tables still name.
                p.dead_base.push_back(ob);
                p.dead_len.push_back(p.dead_b[l]);
                if (p.old_dev[l] != nullptr && p.old_dev[l] != ob) {
                    p.dead_base.push_back(p.old_dev[l]);
                    p.dead_len.push_back(p.dead_b[l]);
                }
            }
            if (p.stopped >= 0) {
                // a layer this card never published still holds every expert of its own, so only what really went
                // back may be called dropped
                for (size_t i = (size_t) p.stopped * NEXP; i < nidx; ++i) p.gone[i] = 0;
                // FNX_L2_DIRECT_LOAD: an arena row never had a page-locked block on this card, so stopping at a
                // later layer cannot put its original back. It stays dropped; only a copy this card really still
                // holds goes back to not-dropped.
                if (c.direct)
                    for (size_t i = (size_t) p.stopped * NEXP; i < nidx; ++i)
                        if (i < c.at.size() && c.at[i] >= 0) p.gone[i] = 1;
            }
            if (p.freed > cw.host_bytes) p.freed = cw.host_bytes;
            cw.host_bytes -= p.freed;
            cudaDeviceSynchronize();
            p.wrote = true;
        });
    for (int card = 0; card < NCARD; ++card) th[card].join();

    // Every block a card handed back, under both of its names, in the one list the table guard asks about. Merged
    // here because the two cards filled their own lists in parallel; nothing clears it later, because bytes that
    // went back are never alive again - the allocator may lend the same address to somebody new, and that new
    // owner is on the guard's live list, which outranks this one.
    for (int card = 0; card < NCARD; ++card)
        for (size_t q = 0; q < cd[card].dead_base.size(); ++q) {
            Ctx::GivenBack gb;
            gb.base = cd[card].dead_base[q];
            gb.bytes = cd[card].dead_len[q];
            c.freed_spans.push_back(gb);
        }

    size_t freed = 0;
    int gone = 0, with_slot = 0, cards = 0;
    c.dropped_entry.assign(nidx, 0);
    for (size_t i = 0; i < nidx; ++i) {
        bool all_gone = true, all_slot = true;
        for (int card = 0; card < NCARD; ++card) {
            all_gone = all_gone && cd[card].gone[i];
            all_slot = all_slot && (m.cards[card].ec_slot0[i] >= 0);
        }
        if (all_gone) {
            c.dropped_entry[i] = 1;
            ++gone;
            if (all_slot) ++with_slot;
        }
    }
    for (int card = 0; card < NCARD; ++card)
        if (cd[card].wrote) { freed += cd[card].freed; ++cards; }
    c.drop_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    c.dropped = gone > 0 && cards == NCARD;
    // With FNX_L2_DIRECT_LOAD the saving was made before the model finished loading, so round 2 had no block to
    // release and reports 0 - the page-locked RAM that never exists is still what an operator should see beside
    // FNX_MLOCK_AFTER_DROP (model.cpp reads ctx().freed for exactly that line).
    c.freed = freed || !c.direct ? freed : c.direct_bytes;
    c.dropped_experts = gone;
    // Which layers now live in a block this function laid down (Mapped | Portable) and which still live in
    // model.cpp's original (Mapped alone): FNX_L2_DYN's probe samples one block of each kind that is really alive
    // (docs/m3_plan.md sec.9.5). A layer with nothing to give back keeps its original, so its entry stays null; a
    // gate that turned the drop off leaves both vectors empty, which is how the probe tells "no such block" apart
    // from "measured and failed".
    c.new_host.assign((size_t) NCARD * NL, nullptr);
    c.new_host_bytes.assign((size_t) NCARD * NL, 0);
    for (int card = 0; card < NCARD; ++card)
        for (int l = 0; l < NL; ++l) {
            const size_t k = (size_t) card * NL + (size_t) l;
            c.new_host[k] = cd[card].new_h[(size_t) l];
            if (c.new_host[k]) c.new_host_bytes[k] = cd[card].keep[(size_t) l] * cd[card].exp_b[(size_t) l];
        }
    std::fprintf(stderr,
                 "fnx: l2: drop: %d experts gave their RAM copies back: %.2f GiB off the host (%d of %d cards, %.2f s), "
                 "%d of them still with a first-tier slot: the arena is where their weights live now\n",
                 gone, (double) freed / GIB, cards, (int) NCARD, c.drop_seconds, with_slot);
    for (int card = 0; card < NCARD; ++card)
        std::fprintf(stderr, "fnx: l2: drop: card %d %s: %.2f GiB back, %.2f GiB of copies left\n", card,
                     cd[card].wrote ? "gave" : "kept", (double) cd[card].freed / GIB, (double) m.cards[card].host_bytes / GIB);
}

// FNX_L2_DYN's first question, and the one reading the code cannot settle: a re-lay would read expert weights out of
// page-locked RAM that a card's own context reserved, and only one of the two kinds of block was asked to be
// portable. model.cpp:947 reserves the cards' host copies with cudaHostAllocMapped alone; the smaller block
// drop_host lays down (l2_offload.cu:556) adds cudaHostAllocPortable. So ask the tier's own context to name one live
// block of each kind, read out of it and write into it, and print what came back. The read only reads a live block
// and the write only lands in scratch of the tier's own, so no weight, no entry of at[], no card expert table and no
// tier map moves: the run that measures answers exactly what it answers with the knob off. sec.9.5 of
// docs/m3_plan.md, and the answer decides whether a re-lay must copy through a block it laid down itself.
void probe_pinned(Model& m, int kind)
{
    Ctx& c = shared();
    if (dyn_mode() < 1) return;   // off: no CUDA call, no table read, no word printed
    Ctx::Probe& pr = kind ? c.probe_portable : c.probe_mapped;
    pr.ran = true;
    const char* which = kind ? "portable" : "mapped";
    const unsigned flags = kind ? (unsigned) (cudaHostAllocMapped | cudaHostAllocPortable) : (unsigned) cudaHostAllocMapped;
    if (!c.ok || !c.arena) {
        std::fprintf(stderr, "fnx: l2: dyn: probe %s: off: the tier is off, so there is no context to ask\n", which);
        return;
    }
    const size_t nidx = (size_t) NL * NEXP;

    // one live block of this kind, found in the tables the cards are reading now. A layer keeps model.cpp's original
    // only when drop_host had nothing to shrink there; a layer it did shrink gave the original back at :619, so the
    // new_host record is the whole of what is alive. Inside either block the rows run from its first byte in expert
    // order, which is the same assumption drop_host's own first round makes (l2_offload.cu:515-522).
    int fcard = -1, flayer = -1;
    char* base = nullptr;
    size_t bytes = 0;
    for (int card = 0; card < NCARD && !base; ++card) {
        const CardW& cw = m.cards[(size_t) card];
        for (int l = 0; l < NL && !base; ++l) {
            const size_t k = (size_t) card * NL + (size_t) l;
            const bool was_relaid = k < c.new_host.size() && c.new_host[k] != nullptr;
            if ((kind != 0) != was_relaid) continue;
            const size_t gs = cw.L[(size_t) l].gu_e_stride, ds = cw.L[(size_t) l].down_e_stride;
            if (!gs || !ds) continue;
            char* first = nullptr;
            size_t rows = 0;
            for (int e = 0; e < NEXP; ++e) {
                const size_t i = (size_t) l * NEXP + (size_t) e;
                if (i >= nidx || i >= cw.cpu_host_gu.size() || !cw.cpu_host_gu[i]) continue;
                if (!first) first = (char*) cw.cpu_host_gu[i];
                ++rows;
            }
            if (!first || !rows) continue;
            base = was_relaid ? c.new_host[k] : first;
            bytes = rows * (gs + ds);
            if (was_relaid && k < c.new_host_bytes.size() && c.new_host_bytes[k] && c.new_host_bytes[k] < bytes)
                bytes = c.new_host_bytes[k];
            fcard = card;
            flayer = l;
        }
    }
    pr.found = base != nullptr;
    pr.card = fcard;
    if (!base) {
        std::fprintf(stderr, "fnx: l2: dyn: probe %s: nothing to sample: %s\n", which,
                     kind ? "no layer of either card was re-laid, so no block of these flags exists (measure it with "
                            "FNX_L2_DROP_HOST on)"
                          : "every layer of both cards was re-laid, so no original of these flags is left (measure it "
                            "with FNX_L2_DROP_HOST=0)");
        return;
    }

    size_t want = bytes < PROBE_XDEV_BYTES ? bytes : PROBE_XDEV_BYTES;
    std::string bad;
    // a twin of the block, reserved by the card that owns the original and with the flags of the kind being asked
    // about: that is the shape the write-back of a re-lay arrives in, so writing into it measures the same thing
    char* twin = nullptr;
    {
        OnDevice on_card(m.cards[(size_t) fcard].dev);
        if (!on_card.ok) bad = "cudaSetDevice(" + std::to_string(m.cards[(size_t) fcard].dev) + ") failed";
        else if (cudaHostAlloc((void**) &twin, want, flags) != cudaSuccess) {
            twin = nullptr;
            bad = "card " + std::to_string(m.cards[(size_t) fcard].dev) + " could not reserve a page-locked twin of these flags";
        }
    }
    pr.bytes = want;
    char* scratch = nullptr;
    bool ours = false;
    {
        OnDevice on_tier(c.dev);
        if (!on_tier.ok) bad = "cudaSetDevice(" + std::to_string(c.dev) + ") failed";
        else {
            void* dp = nullptr;
            pr.map_ok = cudaHostGetDevicePointer(&dp, (void*) base, 0) == cudaSuccess;
            // the arena's untouched tail is already paid for and nobody reads it (it is the room M3's demotion would
            // overwrite); a card whose arena came out full gets a buffer of its own instead, smaller if need be
            if (c.demote_room >= want) scratch = c.arena + c.moved;
            else
                for (size_t sz = want; sz >= MIB && !scratch; sz /= 2) {
                    if (cudaMalloc((void**) &scratch, sz) == cudaSuccess) {
                        ours = true;
                        want = sz < want ? sz : want;
                        pr.bytes = want;
                    } else
                        scratch = nullptr;
                }
            if (!scratch) bad = "the tier has nothing to read into (neither its arena tail nor a cudaMalloc of 1 MiB)";
            else {
                const size_t raw_n = want < PROBE_RAW_BYTES ? want : PROBE_RAW_BYTES;
                pr.raw_ok = cudaMemcpy(scratch, (const void*) base, raw_n, cudaMemcpyHostToDevice) == cudaSuccess;
                (void) cudaGetLastError();   // an unmapped raw address is this probe's answer, not the run's error
                if (pr.map_ok) {
                    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
                    if (cudaMemcpy(scratch, (const char*) dp, want, cudaMemcpyHostToDevice) == cudaSuccess) {
                        pr.h2d_ok = true;
                        const double s = seconds_since(t0);
                        pr.h2d_gbs = s > 0 ? (double) want / s / 1e9 : 0;
                    } else
                        bad = std::string("the tier could not read the block: ") + cudaGetErrorString(cudaGetLastError());
                } else
                    bad = "cudaHostGetDevicePointer named nothing for this block";
                if (twin) {
                    const std::chrono::steady_clock::time_point t1 = std::chrono::steady_clock::now();
                    if (cudaMemcpy(twin, c.arena, want, cudaMemcpyDeviceToHost) == cudaSuccess) {
                        pr.d2h_ok = true;
                        const double s = seconds_since(t1);
                        pr.d2h_gbs = s > 0 ? (double) want / s / 1e9 : 0;
                    } else {
                        const std::string w = std::string("the tier could not write the twin: ") + cudaGetErrorString(cudaGetLastError());
                        bad = bad.empty() ? w : bad + ", " + w;
                    }
                }
            }
            if (ours) cudaFree(scratch);
        }
    }
    if (twin) {
        OnDevice on_card(m.cards[(size_t) fcard].dev);
        cudaFreeHost(twin);
    }
    const std::string tail = bad.empty() ? std::string() : (", " + bad);
    std::fprintf(stderr,
                 "fnx: l2: dyn: probe %s: card %d layer %d: %zu B of a %zu B block: the tier's name for it %s, reads "
                 "%.2f GB/s, writes %.2f GB/s, the raw host address %s%s\n",
                 which, fcard, flayer, pr.bytes, bytes, pr.map_ok ? "ok" : "no", pr.h2d_gbs, pr.d2h_gbs,
                 pr.raw_ok ? "reads too" : "does not read", tail.c_str());
}

// ── Which rows the cards' own cache (L1) answers for good, worked out ONCE a process ─────────────────────
//
// Three places trade arena (L2) rows against the cards' first tier, and all three have to answer "does a first-tier
// seat hold this row?" the same way: the idle refill's scan (idle_fill below), the dry-run's candidate split
// (note_route_counts) and the re-lay itself (relay_picks). They have been reading two different tables, and under
// FNX_ZERO_BOOT only one of them is alive:
//
//   * cw.ec_slot0 is the snapshot the LOADER took (model.hpp:242, filled at model.cpp:522). A zero boot seats
//     nothing at load, so that table stays all -1 for the whole run: zero_hydrate writes the cards' LIVE tables
//     (engine.cu:1675-1706) and never touches the snapshot;
//   * the cards' seat plan -- each pool's capacity spent in the profile's hot order, plus a graduation's organs --
//     is fixed before a byte is read and is exactly the set the loader fills (l2_fill_order.hpp:79-134).
//
// The 8010 grow run of 2026-12-30 is why both have to be asked. Its idle refill seated every card seat it had
// ("idle refill has no empty card seat left (24456 seated in all)", engine.cu:1739 -- 12,228 rows on both cards),
// yet every later "l2: dyn: counts" line still printed "0 held by a first-tier slot for good" and offered 11,852
// file-backed candidates, the hottest experts among them (the dry-run's first picks named l40/e121, l3/e503,
// l44/e352): rows the two 2080 Ti cards answer already, brought up into an arena of 2,970 seats and paying for the
// copy twice. The re-lay's own loop reads the LIVE table, so the swaps it landed were not duplicated ones -- but
// that table is only as full as the refill has got, and the two log lines were reading a table that can never fill.
// Hence the plan: built once, consulted by all three, and under FNX_ZERO_BOOT only. A run WITHOUT FNX_ZERO_BOOT
// never builds one, so its answer stays ec_slot0 byte for byte.
namespace {

struct L1Plan {
    std::vector<unsigned char> rows;   // [NL * NEXP]: 1 = the cards' first tier answers this row
    std::vector<int> order;            // the same rows, hottest first (the idle refill's scan order)
    size_t owned = 0;                  // how many rows the plan named
    size_t named = 0;                  // how many of those are a graduation's organs
    bool usable = false;               // the cards agree about the layout, so the plan means something
    bool built = false;
};

// Safe on an unbuilt or empty plan, which every caller treats as "the plan excludes nothing".
inline bool plan_holds_row(const L1Plan& plan, size_t i) {
    return plan.owned != 0 && i < plan.rows.size() && plan.rows[i] != 0;
}

// Built on the first ask and read-only afterwards. Only the zero-boot paths call it, and it takes no lock but its
// own -- its callers may already hold the banks' lease mutex, as idle_fill and relay_picks do.
const L1Plan& l1_plan(Model& m, int tier_dev)
{
    static std::mutex plan_mu;
    static L1Plan plan;
    std::lock_guard<std::mutex> lock(plan_mu);
    if (plan.built) return plan;
    plan.built = true;
    const size_t n = (size_t) NL * NEXP;
    plan.order.clear();
    plan.order.reserve(n);
    for (size_t i = 0; i < n; ++i) plan.order.push_back((int) i);
    fnx::seat::order_hot_first(plan.order, m.score.size() == n ? m.score.data() : nullptr);
    plan.rows.assign(n, 0);

    // One plan describes both cards only while they agree about the layout, exactly as the idle refill's split
    // required before this was shared: cards that disagree leave the plan empty and every caller admits all rows.
    const ExpertCache& ec0 = m.cards[0].ec;
    bool same = true;
    for (int t = 1; t < NCARD && same; ++t) {
        const ExpertCache& ec = m.cards[(size_t) t].ec;
        if (ec.n_pools != ec0.n_pools) same = false;
        else {
            for (int l = 0; l < NL && same; ++l) same = ec.pool_of[l] == ec0.pool_of[l];
            for (int p = 0; p < EC_POOLS && same; ++p) same = ec.n[p] == ec0.n[p];
        }
    }
    plan.usable = same;

    // A graduation's organs (l2_naturalize.hpp's ledger) go into the cards' cache below the hot cut, and the rows
    // they displace fall back to the tier. Without the list the tier keeps holding rows the cards answer themselves.
    std::vector<unsigned char> forced;
    if (same && fnx::nat::on() && fnx::nat::quota() > 0 && fnx::nat::src() && *fnx::nat::src()) {
        std::vector<fnx::nat::Organ> organs;
        std::string why;
        if (!fnx::nat::load_records(fnx::nat::src(), organs, why)) {
            std::fprintf(stderr,
                         "fnx: l2: card %d idle refill reads no graduation ledger from %s: %s; the tier keeps "
                         "every row the hot cut leaves it\n",
                         tier_dev, fnx::nat::src(), why.c_str());
        } else {
            forced.assign(n, 0);
            for (const fnx::nat::Organ& o : organs) {
                if (o.layer < 0 || o.layer >= NL || o.expert < 0 || o.expert >= NEXP) continue;
                const size_t i = (size_t) o.layer * (size_t) NEXP + (size_t) o.expert;
                if (!forced[i]) {
                    forced[i] = 1;
                    ++plan.named;
                }
            }
        }
    }

    std::vector<int> left(EC_POOLS, 0);
    plan.owned =
        same ? fnx::l2fill::mark_l1_owned(plan.order.data(), n, NEXP, ec0.pool_of, ec0.n, ec0.n_pools, left.data(),
                                          plan.rows.data(), n, forced.empty() ? nullptr : forced.data())
             : 0;
    return plan;
}

}  // namespace

// FNX_L2_DYN's other half, and the number that decides whether M3-2 is worth building at all: ask the picks of the
// passes so far the question a re-lay would ask, and print what it would have covered. The tally is card 0's
// [decode | prompt][NL][NEXP] counters (engine.cu:278-281), which grows over the life of the run and is never
// reset, so what a re-lay would chase is the heat since the last look. Nothing here asks the GPU anything: it reads
// at[] and the cards' host mirrors only, and moves no weight, no entry of at[], no expert table and no tier map, so
// the run answers exactly as it answers with the knob off. docs/m3_plan.md sec.9.6.
void note_route_counts(Model& m, const unsigned* counts, size_t n)
{
    Ctx& c = shared();
    if (dyn_mode() < 1) return;   // off: not one table read, not one word printed
    const size_t nidx = (size_t) NL * NEXP;
    if (!c.ok || !c.arena || c.at.size() != nidx) return;
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    static bool shape_said = false;                 // a tally that was never turned on is said once, not per reply
    static std::vector<unsigned long long> last;    // the tally as of the previous look
    if (!counts || n != 2 * nidx) {
        if (!shape_said) {
            shape_said = true;
            std::fprintf(stderr, "fnx: l2: dyn: counts: want %zu counters, got %zu: FNX_ROUTE_COUNT=1 is what turns them on\n",
                         (size_t) (2 * nidx), n);
        }
        return;
    }

    std::vector<unsigned long long> cum(nidx, 0), heat(nidx, 0);
    unsigned long long total = 0, since = 0;
    for (size_t i = 0; i < nidx; ++i) {
        cum[i] = (unsigned long long) counts[i] + (unsigned long long) counts[nidx + i];
        total += cum[i];
    }
    const bool had = last.size() == nidx;
    for (size_t i = 0; i < nidx; ++i) {
        heat[i] = had && cum[i] >= last[i] ? cum[i] - last[i] : cum[i];
        since += heat[i];
    }
    last = cum;
    if (!since) return;   // nothing was routed since the last look

    // who the arena already covers, and what one re-lay could reach. An expert outside the arena counts while every
    // card still holds its page-locked copy. One with none used to be one number, and under FNX_ZERO_BOOT that number
    // lied: it counted the rows a first-tier VRAM slot holds for good TOGETHER with the rows a zero boot simply never
    // page-locked -- and those are the same bytes, readable out of the model's own file, that a re-lay can bring up
    // (Step 8z). The 8010 grow run of 2026-12-30 read "0 outside with a RAM copy, 20403 outside with none (a
    // first-tier slot for good)" over 211,084 picks it had not covered, and every one of those 20,403 was a row the
    // file could answer. So the three are counted apart now, and the file-backed ones are candidates.
    //
    // That same run then showed the split was still not enough: the first-tier count stayed 0 after the idle refill
    // had seated every card seat it had, because the table asked here (cw.ec_slot0) is the loader's snapshot and a
    // zero boot's loader seats nothing. The cards' seat plan is asked alongside it now (l1_plan above). With
    // FNX_ZERO_BOOT off no plan is built at all, and the answer below is the one a classic run has always given.
    std::vector<int> inside, outside;
    size_t resident = 0, no_ram = 0, no_ram_slot = 0, no_ram_file = 0;
    unsigned long long covered = 0;
    const bool zb = fnx::zero_boot();
    const bool fdyn = zb && dyn_file_on() != 0;   // FNX_L2_DYN_FILE, consulted under FNX_ZERO_BOOT only
    static const L1Plan k_no_plan;                // a run with no zero boot reads no plan at all
    const L1Plan& plan = zb ? l1_plan(m, c.dev) : k_no_plan;
    for (size_t i = 0; i < nidx; ++i) {
        if (c.at[i] >= 0) {
            ++resident;
            covered += heat[i];
            inside.push_back((int) i);
            continue;
        }
        bool ram = true;
        for (int t = 0; t < NCARD; ++t) {
            const CardW& cw = m.cards[(size_t) t];
            if (i >= cw.cpu_host_gu.size() || i >= cw.cpu_host_dn.size() || !cw.cpu_host_gu[i] || !cw.cpu_host_dn[i]) {
                ram = false;
                break;
            }
        }
        if (!ram) {
            if (!heat[i]) continue;
            ++no_ram;
            // A first-tier seat answers this row out of the card's own VRAM for good -- and which table can SAY so
            // differs. The slot table as the load left it (read below, the same one the victim count uses) answers
            // for a classic run, while a zero boot's snapshot is all -1 and its seat plan is what names the rows the
            // cards were built to hold. Without either, and with FNX_L2_DYN_FILE on, the model's own file is what
            // stands behind the row: a candidate.
            bool slot = true;
            for (int t = 0; t < NCARD; ++t) {
                const CardW& cw = m.cards[(size_t) t];
                if ((size_t) i >= cw.ec_slot0.size() || cw.ec_slot0[(size_t) i] < 0) { slot = false; break; }
            }
            if (relay::held_by_a_first_tier_seat(zb, plan_holds_row(plan, i), slot)) { ++no_ram_slot; continue; }
            if (!fdyn) continue;
            ++no_ram_file;
            outside.push_back((int) i);
            continue;
        }
        if (heat[i]) outside.push_back((int) i);
    }

    // A newcomer takes the victim's arena row and the victim takes the newcomer's RAM rows, so one 1-for-1 swap needs
    // the two layers described alike on every card: the pool's row layout (dn_off, slot_bytes) and the host row
    // (gate|up and down strides). Those four numbers per card are the key; docs/m3_plan.md sec.9.8.
    const auto shape_of = [&](int l) { return shape_key(m, l); };
    std::map<std::vector<unsigned long long>, std::vector<int>> cold;   // this shape's residents, coldest first
    for (int i : inside) cold[shape_of(i / NEXP)].push_back(i);
    for (auto& kv : cold)
        std::stable_sort(kv.second.begin(), kv.second.end(), [&](int a, int b) { return heat[a] < heat[b]; });
    std::map<std::vector<unsigned long long>, size_t> used;   // how many of this shape's coldest are already matched

    std::stable_sort(outside.begin(), outside.end(), [&](int a, int b) { return heat[a] > heat[b]; });
    size_t ask = dyn_swap_n() > 0 ? (size_t) dyn_swap_n() : resident;
    if (ask > resident) ask = resident;
    if (ask > outside.size()) ask = outside.size();
    size_t pairs = 0, no_shape = 0, copy_bytes = 0, slot_victims = 0;
    unsigned long long moved = 0;
    std::vector<std::pair<int, int>> shown;   // the first few newcomer -> victim pairs, for the log
    for (int ni : outside) {
        if (pairs >= ask) break;
        const std::vector<unsigned long long> k = shape_of(ni / NEXP);
        if (k.empty()) { ++no_shape; continue; }
        const auto it = cold.find(k);
        if (it == cold.end()) { ++no_shape; continue; }
        size_t& u = used[k];
        if (u >= it->second.size()) { ++no_shape; continue; }
        const int vi = it->second[u];
        ++u;
        ++pairs;
        moved += heat[ni];
        const int lv = ni / NEXP;
        if (lv >= 0 && (size_t) lv < c.expert_bytes.size()) copy_bytes += c.expert_bytes[(size_t) lv];
        // a victim that still holds one of the card's VRAM slots loses nothing but its RAM mirror: its weights stay
        // in the slot, so only host entries come back (sec.9.9). The host side of the cards' slot table is the
        // snapshot taken at load, so say as much rather than claim it is the live one -- and under FNX_ZERO_BOOT that
        // snapshot is all -1, where the seat plan below is what names those rows.
        bool holds = true;
        for (int t = 0; t < NCARD; ++t) {
            const CardW& cw = m.cards[(size_t) t];
            if ((size_t) vi >= cw.ec_slot0.size() || cw.ec_slot0[(size_t) vi] < 0) { holds = false; break; }
        }
        if (relay::held_by_a_first_tier_seat(zb, plan_holds_row(plan, (size_t) vi), holds)) ++slot_victims;
        if (shown.size() < 5) shown.push_back({ni, vi});
    }

    // how long one such re-lay would take: the newcomers' bytes in over PCIe, the victims' bytes back into RAM. The
    // fill of setup() already timed the first direction against the same page-locked blocks; the probe's write-back
    // number, when the knob ran it, is the second.
    const double gbs_in = c.h2d_pinned_gbs > 0 ? c.h2d_pinned_gbs : c.probe_mapped.h2d_gbs;
    const double gbs_back = c.probe_mapped.d2h_gbs > 0 ? c.probe_mapped.d2h_gbs : c.d2h_gbs;
    std::string when;
    if (gbs_in > 0 || gbs_back > 0) {
        char num[96];
        const double secs = (gbs_in > 0 ? (double) copy_bytes / gbs_in / 1e9 : 0) +
                            (gbs_back > 0 ? (double) copy_bytes / gbs_back / 1e9 : 0);
        std::snprintf(num, sizeof num, ", %.2f s of copy at %.2f GB/s in and %.2f GB/s back", secs, gbs_in, gbs_back);
        when = num;
    } else
        when = ", no copy speed measured to price it with";

    // The parenthetical says WHICH table named the first-tier victims, because the two answer differently: a classic
    // run's snapshot is the truth, a zero boot's is all -1 and its seat plan is what names those rows.
    const std::string slot_note =
        zb ? " (the cards' own seats, as their plan was built with them)" : " (as the cards' table read it at load)";
    if (fdyn)
        std::fprintf(stderr,
                     "fnx: l2: dyn: counts: %llu picks since the last look, %llu in all; %llu of them an expert the arena "
                     "holds (%.1f%%); %zu experts resident, %zu outside with a RAM copy, %zu outside with only the "
                     "model's own file behind them, %zu held by a first-tier slot for good\n",
                     since, total, covered, 100.0 * (double) covered / (double) since, resident,
                     outside.size() - no_ram_file, no_ram_file, no_ram_slot);
    else
        std::fprintf(stderr,
                     "fnx: l2: dyn: counts: %llu picks since the last look, %llu in all; %llu of them an expert the arena "
                     "holds (%.1f%%); %zu experts resident, %zu outside with a RAM copy, %zu outside with none (a "
                     "first-tier slot for good)\n",
                     since, total, covered, 100.0 * (double) covered / (double) since, resident, outside.size(), no_ram);
    std::fprintf(stderr,
                 "fnx: l2: dyn: dry-run: the hottest %zu outside for the coldest %zu inside would have covered %llu "
                 "more picks (%.1f%% -> %.1f%%); %zu found no partner of their shape, %zu victims still hold a "
                 "first-tier slot%s%s\n",
                 ask, pairs, moved, 100.0 * (double) covered / (double) since,
                 100.0 * (double) (covered + moved) / (double) since, no_shape, slot_victims, slot_note.c_str(),
                 when.c_str());
    if (!shown.empty()) {
        std::string line;
        for (size_t k = 0; k < shown.size(); ++k) {
            char buf[96];
            std::snprintf(buf, sizeof buf, "%sl%d/e%d %llu -> victim l%d/e%d", k ? "; " : "", shown[k].first / NEXP,
                          shown[k].first % NEXP, heat[(size_t) shown[k].first], shown[k].second / NEXP,
                          shown[k].second % NEXP);
            line += buf;
        }
        std::fprintf(stderr, "fnx: l2: dyn: dry-run: first picks: %s\n", line.c_str());
    }

    // Step 8z B-1's own line, and the one number that decides whether B-1 did what it claims: what the page-locked
    // cold pools hold, once a look. Now that the prompt pass cuts its cold rows straight into its own stage
    // (src/prefill.cu's FNX_ZB_PF_DIRECT road), the only asks left are the decode's -- so `built` and `mapped` should
    // sit at what the decode needs and stay there, `dropped` should stop moving, and the model's bytes should stay
    // where the operating system put them: ONE copy, in the page cache it can hand back under pressure, not twice
    // with a page-locked duplicate in between (logs/tmp/s8z_prefill_and_tier_fill_audit.md sec.2). Said under
    // FNX_ZERO_BOOT only, beside the two lines a dyn run already prints, so a classic run prints nothing new.
    if (zb) {
        fnx::l3::Stats agg = {};
        size_t pools = 0;
        for (int t = 0; t < NCARD; ++t) {
            const std::vector<std::unique_ptr<ColdPool>>& cps = m.cards[(size_t) t].cold_pool;
            for (int l = 0; l < NL; ++l) {
                if ((size_t) l >= cps.size() || !cps[(size_t) l] || !cps[(size_t) l]->pool) continue;
                const fnx::l3::Stats s = cps[(size_t) l]->pool->stats();
                ++pools;
                agg.built += s.built;
                agg.dropped += s.dropped;
                agg.seeded += s.seeded;                 // Step 8z M3 column 2: rows planted from bytes a pass had read
                agg.promoted_drops += s.promoted_drops;  // ... and the frames a higher tier made redundant again
                agg.refused += s.refused;
                agg.refused_building += s.refused_building;
                agg.refused_room += s.refused_room;
                agg.refused_source += s.refused_source;
                agg.peek_hits += s.peek_hits;
                agg.peek_miss += s.peek_miss;
                agg.ready_rows += s.ready_rows;
                agg.building_rows += s.building_rows;
                agg.pinned_rows += s.pinned_rows;
                agg.mapped_bytes += s.mapped_bytes;
                agg.cap_bytes += s.cap_bytes;
            }
        }
        if (pools) {
            // Step 8z B-1b / D-1 / B-1c's own additions to that line. The `%llu of %llu` is every look that asked
            // these pools before walking the file: the prompt pass's cold rows (B-1b), and since B-1c the tier
            // stream's slot rows too (src/l2_pf.cu) -- which is why the same bench that printed
            // "prompt found 0 of 0 rows already here" beside "l2pf: slot rows prewarmed from the file 18.57 GiB"
            // now says what was really found. What makes M honest is two different habits, one per road: the prompt
            // pass peeks EVERY row of its cut, hit or miss (src/prefill.cu:2017 and :2214), so both halves of the
            // tally arrive by themselves; the tier's fill throws the misses away in front of peek() to save the walk,
            // and reports them with l3_pool.hpp::note_mask_misses() so they still stand up in M. They did not used
            // to: a filtered miss was invisible, and the line printed "found 49626 of 49626" -- a perfect rate for a
            // fill that answered 3.45 GiB of the ~37 GiB it wanted out of RAM (logs/tmp/s8z_b1c_systest.log:103).
            // So: hits rising while the prewarm bytes fall is the win, and hits staying at zero while `built` climbs
            // says the pool is holding rows nobody asked for -- a seated duplicate, not a working set. `refused` alone
            // could not tell an operator anything useful (5,737,245 of them in one run, no reason attached): the
            // three-way split says whether the bound is too small (room), whether the file cannot answer (source) or
            // whether threads are simply beating each other to the same row (building).
            std::fprintf(stderr,
                         "fnx: l3: pool: %zu pools hold %llu of %llu MiB page-locked, %d ready / %d building / %d "
                         "pinned rows; %llu built, %llu dropped, %llu refused since boot"
                         " (room %llu, source %llu, building %llu), the prompt pass and the tier's fills found"
                         " %llu of %llu rows already here"
                         " (fast pin %s); the prompt pass cuts %s; %llu seeded, %llu frames back from promoted rows\n",
                         pools, (unsigned long long) (agg.mapped_bytes >> 20), (unsigned long long) (agg.cap_bytes >> 20),
                         agg.ready_rows, agg.building_rows, agg.pinned_rows, agg.built, agg.dropped, agg.refused,
                         agg.refused_room, agg.refused_source, agg.refused_building, agg.peek_hits,
                         agg.peek_hits + agg.peek_miss, fnx::l3::fast_pin() ? "on" : "off",
                         fnx::seat::zb_pf_direct() ? "straight into its stage (FNX_ZB_PF_DIRECT)"
                                                   : "up through the pool (FNX_ZB_PF_DIRECT=0)",
                         agg.seeded, agg.promoted_drops);
        }
    }
}

// M3-2's first real step (docs/m3_plan.md sec.9.10 / 9.11), behind FNX_L2_DYN=2 and called at the same pass boundary
// as the dry-run above: make that re-lay happen. The hottest experts host RAM still holds take the arena rows of the
// coldest residents, and each victim takes the newcomer's page-locked row in its place, so host RAM neither grows nor
// shrinks and what M3-1 gave back stays given back. The order below is the whole safety argument:
//   1. read the cards' live slot table first, so a victim that still holds a first-tier VRAM slot is known before
//      anything is chosen - it keeps that slot's pointer and only its host entries come back (sec.9.9);
//   2. park the victims in both pick maps: no new pick reaches their rows, and no byte or table has moved yet, so
//      relayout() is that step's undo;
//   3. wait for the tier to be genuinely idle, then synchronize both cards and the tier, so nothing is in flight over
//      a row about to be overwritten;
//   4. move the bytes - victim's row into page-locked scratch, newcomer's RAM into the row, and only once the RAM
//      copies are gone (FNX_L2_DROP_HOST) the scratch back into the newcomer's RAM row, which is the row the victim
//      gets in exchange. With that knob at 0 every victim still owns its own RAM copy, so no host table and no mirror
//      moves at all and a re-lay cannot be told from the run that never had one;
//   5. publish: the six card tables all-or-nothing (down, rebuilt, up), then the host mirrors, then at[], then
//      relayout(). Anything that fails puts the bytes back the way they came and the tables back as they were read,
//      and stops re-laying for the rest of the run rather than pointing a card at a weight it no longer owns.
void relay_picks(Model& m, const unsigned* counts, size_t n)
{
    Ctx& c = shared();
    if (dyn_mode() < 2) return;   // off, or step 0 watching: not one table read, not one byte moved
    if (q2::on()) return;   // FNX_L2_2Q trades between rounds instead: its own boundary owns the arena
    const size_t nidx = (size_t) NL * NEXP;
    if (!c.ok || !c.arena || c.at.size() != nidx) return;
    if (!counts || n != 2 * nidx) return;   // nothing to rank; the dry-run has already said so once
    if (!dec_maps()) return;   // no decode tier for a card: its picks never went near the arena

    // the same mutex a bank lease takes to drain this function: a hand-back and a re-lay may never cross
    std::lock_guard<std::mutex> lock(banks_lease_mu);
    static bool off_forever = false;   // one failed re-lay and this run never tries again
    if (off_forever) return;
    static std::map<std::string, bool> said;
    const auto say = [&](const char* why) {
        if (said.find(why) != said.end()) return;   // every pass boundary would otherwise repeat it
        said[why] = true;
        std::fprintf(stderr, "fnx: l2: dyn: swap: off: %s%c", why, 10);
    };
    // A bank lease holds the tier: a hand-back is rewriting the bank table right now, so a bank can go unmapped
    // between the pick and the copy, and a write into it would be silent. A bank that is simply out is not a reason
    // to stop: the pick loop below asks the ledger about every seat it lands on, and every row still live sits in a
    // bank that is still up - which is how the tier keeps trading behind a borrower instead of freezing with it.
    if (banks_lease.load(std::memory_order_acquire) > 0) {
        say("a bank lease holds the tier");
        return;
    }
    static std::vector<unsigned long long> last;   // the tally as of the last re-lay that actually landed
    static Seg* dseg = nullptr;                    // one segment at a time, for the tier's own fold
    static unsigned long long* dfold = nullptr;
    static char* stash = nullptr;                  // the victims' rows, page-locked, while the newcomers move in
    static size_t stash_bytes = 0;

    // ---- what is hot: the same difference the dry-run reads, but kept here only while a re-lay lands, so a pass that
    //      was too small (or let the tier finish its round) does not silently throw its picks away
    std::vector<unsigned long long> cum(nidx, 0), heat(nidx, 0);
    for (size_t i = 0; i < nidx; ++i) cum[i] = (unsigned long long) counts[i] + (unsigned long long) counts[nidx + i];
    const bool had = last.size() == nidx;
    unsigned long long since = 0, covered = 0;
    for (size_t i = 0; i < nidx; ++i) {
        heat[i] = had && cum[i] >= last[i] ? cum[i] - last[i] : cum[i];
        since += heat[i];
        if (c.at[i] >= 0) covered += heat[i];
    }
    // The floor, and Step 8z B-4's warm-up window in front of it. FNX_L2_DYN_MIN_PICKS (16,384) is there to stop a
    // five-token question from re-laying the tier over noise, and under FNX_ZERO_BOOT it also stops the FIRST re-lay
    // of a cold arena: the 8010 grow run of 2026-12-30 held 9.6% cover through its first long prompt because no look
    // was worth trading until the picks had climbed past the floor, and by then the prompt was done. A cold arena is
    // the one case where trading early pays -- the ranking that comes back is the workload's own -- so the first
    // FNX_L2_DYN_WARMUP_LOOKS looks (default 4) clear a quarter of the floor instead. The count is of looks that got
    // past the floor, warm or not, so the window is bounded by construction and a run that keeps trading lands on the
    // named floor after four of them whatever else happens. Off, or with FNX_ZERO_BOOT off, this is the floor it was.
    static unsigned long long warm_looks = 0;
    const unsigned long long named_floor = dyn_min_picks() > 0 ? (unsigned long long) dyn_min_picks() : 0;
    const bool zb_warm = fnx::zero_boot() && dyn_warmup() != 0;
    const unsigned long long floor_pick = zb_warm ? dyn_warmup_floor(named_floor, warm_looks) : named_floor;
    if (!since || since < floor_pick) return;   // a five-token ask is not worth re-laying over
    if (zb_warm) {
        static bool said_warm = false;
        if (!said_warm && floor_pick != named_floor) {
            said_warm = true;
            std::fprintf(stderr, "fnx: l2: dyn: warm-up: the arena has never been re-laid, so the first %lld looks "
                                 "trade from %llu picks instead of %llu (FNX_L2_DYN_WARMUP=0 for the named floor)\n",
                         dyn_warmup_looks(), floor_pick, named_floor);
        }
        ++warm_looks;
    }

    // ---- the cards' live slot table, read this boundary: the decode cache (moe.cuh) moves slots between experts
    //      while the engine runs, so the snapshot taken at load cannot say who holds one now (sec.9.9)
    std::vector<std::vector<int>> slot((size_t) NCARD);
    for (int t = 0; t < NCARD; ++t) {
        const CardW& cw = m.cards[(size_t) t];
        slot[(size_t) t].assign(nidx, -1);
        if (!cw.ec.slot_of) {
            say("a card has no first-tier slot table to read");
            return;
        }
        OnDevice on_card(cw.dev);
        if (!on_card.ok ||
            cudaMemcpy(slot[(size_t) t].data(), cw.ec.slot_of, nidx * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) {
            say("a card's live first-tier slot table would not come down");
            return;
        }
    }
    const auto holds_slot = [&](size_t i) {
        for (int t = 0; t < NCARD; ++t)
            if (slot[(size_t) t][i] < 0) return false;
        return true;
    };


    // Step 8z (2026-12-30 grow run): a zero boot's cards sit up only as its idle refill seats them, so the live
    // table above is only as full as the refill has got -- and the loader's snapshot it used to be is all -1 for
    // such a run. Ask the cards' seat plan as well, so a row the first tier was built to answer is never offered to
    // the arena a second time. Without FNX_ZERO_BOOT no plan is built and holds_slot answers exactly as it always
    // did, so a classic run trades on the same table it always read.
    static const L1Plan k_no_plan_relay;
    const bool zb_relay = fnx::zero_boot();
    const L1Plan& zb_plan = zb_relay ? l1_plan(m, c.dev) : k_no_plan_relay;
    const auto first_tier_holds = [&](size_t i) {
        return holds_slot(i) || (zb_relay && plan_holds_row(zb_plan, i));
    };
    // ---- Step 8z Phase O1 (2): empty seats BEFORE this pass's 1-for-1 trade.
    //
    //      The trade below needs a victim: it frees a resident row to seat a hot one. A seat that owns nobody needs
    //      no victim at all, so a hot row that could go there is worth MORE than the same row bought with a victim -
    //      and until now the trade ran first, took the victim, and left the unowned seat for the next pass. Filling
    //      it here is also what makes the trade's own candidate list shrink by itself: plan_seat_fill() skips every
    //      entry at[i] >= 0, so a row this landed is no longer a newcomer, and once the seats close this boundary
    //      falls through to the 1-for-1 swap it always ran.
    //
    //      The ranking is this look's heat, with one subtraction: a row a card already answers from its own VRAM
    //      (a live first-tier slot, or the zero boot's seat plan) is not this tier's to warm, exactly as the trade's
    //      may_be_newcomer says. plan_seat_fill() treats a named heat of 0 as "not wanted", so the subtraction is
    //      the same fact stated once. The caps are the policy's own: FNX_L2_DYN_N bounds one re-lay's pairs, so it
    //      bounds one seat fill's rows too (FNX_L2_BANK_SEAT_FILL_ROWS/MIB cap it from the other side, and the
    //      smaller of the two wins). Nothing about the trade changes, and its tally baseline (`last`) is not moved
    //      here, so a boundary that only filled seats loses none of its picks.
    std::vector<unsigned long long> seat_heat(heat);
    for (size_t i = 0; i < nidx; ++i)
        if (first_tier_holds(i)) seat_heat[i] = 0;
    int seat_rows = banks::seat_fill_rows_cap();
    if (dyn_swap_n() > 0 && (long long) seat_rows > dyn_swap_n()) seat_rows = (int) dyn_swap_n();
    fill_empty_seats(m, seat_heat.data(), seat_rows, banks::seat_fill_bytes_cap(), "pass boundary");

    // ---- how one expert of each layer is laid out, on every card and in the arena. A re-lay puts the newcomer's
    //      bytes where the victim's row sits, so the two must be described alike: the pool's row (dn_off,
    //      slot_bytes) and the host row's two strides must agree, and the arena row must be the cards' slices packed
    //      in card order exactly the way setup() filled it (sec.9.8). Four numbers per card answer it.
    struct Lay {
        bool ok = false;
        size_t need = 0;
        size_t pre[(size_t) NCARD] = {};
        size_t gs[(size_t) NCARD] = {};
        size_t ds[(size_t) NCARD] = {};
    };
    std::vector<Lay> lay((size_t) NL);
    for (int l = 0; l < NL; ++l) {
        Lay ly;
        bool bad = false;
        for (int t = 0; t < NCARD; ++t) {
            const CardW& cw = m.cards[(size_t) t];
            const int p = cw.ec.pool_of[l];
            const size_t gs = cw.L[(size_t) l].gu_e_stride, ds = cw.L[(size_t) l].down_e_stride;
            if (p < 0 || p >= EC_POOLS || gs == 0 || ds == 0 || cw.ec.dn_off[p] != gs || cw.ec.slot_bytes[p] != gs + ds) {
                bad = true;
                break;
            }
            ly.gs[(size_t) t] = gs;
            ly.ds[(size_t) t] = ds;
        }
        if (bad) continue;
        size_t acc = 0;
        for (int t = 0; t < NCARD; ++t) {
            ly.pre[(size_t) t] = acc;
            acc += m.cards[(size_t) t].ec.slot_bytes[m.cards[(size_t) t].ec.pool_of[l]];
        }
        ly.need = acc;
        ly.ok = acc > 0;
        lay[(size_t) l] = ly;
    }
    const auto key_of = [&](int l) { return lay[(size_t) l].ok ? shape_key(m, l) : std::vector<unsigned long long>(); };
    // Is a seat tradeable: a real offset, into a span of the arena every bank of which the card still maps? The
    // ledger owns the mapped half, and short-circuiting the offset half keeps a seat of -1 (what a demote leaves)
    // away from the ledger's walk. Asked at the pick, at the copy, and in the undo, so the three can never disagree
    // about when a row stopped being real - an answer that used to be written down three different ways.
    const auto seat_real = [&](long long seat, size_t bytes) {
        return relay::seat_is_real(seat, seat >= 0 && banks::span_live((size_t) seat, bytes));
    };

    // ---- Step 8z: FNX_ZERO_BOOT's second way in, and the one door a resident row needs before it may be freed.
    //
    //      A zero boot has no page-locked expert originals at all, so the test below ("still have a page-locked copy
    //      on every card") answers no for every row the model has and the tier trades nothing: the 8010 grow run of
    //      2026-12-30 sat at 9.6% covered with "0 outside with a RAM copy" and a dry-run of 0 pairs, while the classic
    //      run next door moved 64 pairs in 22 ms. With FNX_L2_DYN_FILE on -- and only under FNX_ZERO_BOOT, because a
    //      classic run's answer is its RAM copy -- such a row is admitted through may_be_newcomer's `file_pair` fact
    //      instead: the bytes come UP out of the model's own mapping, by the same two reads the idle refill uses, and
    //      the victim is dropped clean because its bytes are in that same mapping. Nothing on this path writes host
    //      memory, so no RAM row, no card table and no host mirror has to move.
    const bool file_src_ok = fnx::zero_boot() && dyn_file_on() != 0;
    // How far one boundary may go on file bytes alone: FNX_L2_DYN_N still caps the pairs, and this caps the part of a
    // boundary whose bytes have to come off the SSD before anything can move.
    const size_t file_ask = dyn_file_swap_n() > 0 ? (size_t) dyn_file_swap_n() : 0;
    const auto ram_rows = [&](size_t i) {
        for (int t = 0; t < NCARD; ++t) {
            const CardW& cw = m.cards[(size_t) t];
            if (i >= cw.cpu_host_gu.size() || i >= cw.cpu_host_dn.size() || !cw.cpu_host_gu[i] || !cw.cpu_host_dn[i])
                return false;
        }
        return true;
    };
    // Which rows the fold ledger is carrying a difference for. The tier ADDS that difference onto whatever stands in
    // the row (delta_apply.hpp), so a row with a live entry is not a row this tier may write a different expert's
    // bytes over -- it would fold one expert's difference onto another expert's weights. FNX_PF_DELTA_FOLD unset, or
    // no entry for this row, and every resident row answers as it always did.
    const auto fold_holds = [&](size_t i) {
        if (!deltafold::on()) return false;
        deltafold::Entry e;
        return deltafold::get_row((int) i, e) && deltafold::entry_carries_a_value(e);
    };

    // ---- who may trade. A newcomer must sit outside the arena, have been picked this while, hold no first-tier slot
    //      (its weights would then be the card's own, not this tier's to take), still have a page-locked copy on
    //      every card -- or, under FNX_ZERO_BOOT with FNX_L2_DYN_FILE on, be a row the model's own file can answer --
    //      and not be parked in L3 by a bank lease. A victim is any resident of the same shape that the fold ledger
    //      is not carrying, coldest
    //      first. The last of those is the one a demote makes true of hundreds of rows at once: it sets the seat to
    //      -1 and points cpu_host_gu / cpu_host_dn at the lease's held block (l2_banks.cu:1536-1553), so a parked
    //      row answers every OTHER test here and would be taken as a newcomer - the copy would read memory the lease
    //      may let go, the hand-over below would adopt an entry the lease still owns, and the bytes written over the
    //      parked copy would be the row a later promote reads back. The 2Q boundary says the same thing at
    //      l2_offload.cu:1975; here it is may_be_newcomer's parked fact.
    std::vector<int> inside, outside;
    std::vector<unsigned char> from_file(nidx, 0);   // which of these newcomers' bytes have to come out of the file
    for (size_t i = 0; i < nidx; ++i) {
        if (c.at[i] >= 0) {
            inside.push_back((int) i);
            continue;
        }
        if (!heat[i]) continue;
        const bool ram = ram_rows(i);
        const bool file_row = file_src_ok && !ram;
        if (!relay::may_be_newcomer(
                {false, heat[i] != 0, first_tier_holds(i), ram, banks::holds_row((int) i), file_row})) continue;
        if (file_row) from_file[i] = 1;
        outside.push_back((int) i);
    }
    std::map<std::vector<unsigned long long>, std::vector<int>> cold;
    for (int i : inside) cold[key_of(i / NEXP)].push_back(i);
    for (auto& kv : cold) {
        if (kv.first.empty()) {
            kv.second.clear();   // a layer the shapes do not describe trades in neither direction
            continue;
        }
        std::stable_sort(kv.second.begin(), kv.second.end(), [&](int a, int b) { return heat[a] < heat[b]; });
    }
    std::map<std::vector<unsigned long long>, size_t> used;
    std::stable_sort(outside.begin(), outside.end(), [&](int a, int b) { return heat[a] > heat[b]; });

    struct Pair {
        int ni = 0, vi = 0;
        size_t off = 0;
        bool wrote = false;   // the newcomer's RAM row was overwritten, so an undo has to bring it back
        bool file_src = false;    // Step 8z: no RAM row to come up from -- the bytes are staged out of the model's file
        size_t foff = 0;          // and where they sit inside that staging, which is sized by the file pairs alone
    };
    // Step 8z M3 column 4 (and the review's fix 2): one look's trade is sized by the evidence that look actually has,
    // measured against THIS model's long turn -- not against FNX_L2_DYN_MIN_PICKS. `since` counts picks over every
    // layer (:3852-3856 sums [decode|prompt][NL][NEXP]), so one routed row is TOPK x NL picks: on this 48-layer /
    // top-10 build a 70-token probe is 33,600 picks and long-A-cold's 17,445-token prompt is 8,451,000, and 16,384
    // was already behind all of them, which made the ratio dead for every turn over 35 tokens. The basis is
    // FNX_L2_DYN_SHAPE_REF_TOKENS (2,048) x TOPK x NL, so a 32-layer / top-6 model gets its own number from the same
    // word. A look of that length or longer answers the number this file has always used, and FNX_L2_DYN_SHAPE=0 --
    // which is also what a classic environment answers, since shape_on()'s default is fnx::zero_boot() -- is the
    // whole way back.
    const std::size_t dyn_named = dyn_swap_n() > 0 ? (size_t) dyn_swap_n() : 0;   // 0 = as many as the arena holds
    const unsigned long long dyn_basis = fnx::l2dyn::ref_picks(fnx::l2dyn::shape_ref_tokens(), TOPK, NL);
    std::size_t ask = fnx::l2dyn::pairs_ask(fnx::l2dyn::shape_on(), dyn_named, since, dyn_basis);
    if (ask == 0) ask = inside.size();
    if (dyn_named != 0 && ask != dyn_named)
        std::fprintf(stderr, "%s\n", fnx::l2dyn::shape_line(since, dyn_basis, dyn_named, ask).c_str());
    const bool verify = dyn_verify() != 0;
    std::vector<Pair> picked;
    size_t relay_bytes = 0, file_bytes = 0, slot_victims = 0, file_picked = 0;
    unsigned long long moved = 0;
    for (int ni : outside) {
        if (picked.size() >= ask) break;
        const int l = ni / NEXP;
        const Lay& ly = lay[(size_t) l];
        if (!ly.ok || ly.need == 0) continue;
        if (relay_bytes + ly.need > RELAY_STASH_MAX_BYTES) break;   // one re-lay's scratch stays bounded
        const std::vector<unsigned long long> k = key_of(l);
        if (k.empty()) continue;
        const auto it = cold.find(k);
        if (it == cold.end() || it->second.empty()) continue;
        size_t& u = used[k];
        if (u >= it->second.size()) continue;
        const int vi = it->second[u];
        // A resident row the fold ledger is carrying a difference for is not this tier's to free: the tier adds that
        // difference onto whatever stands in the row, so writing another expert's bytes over it would fold one expert's
        // difference onto another expert's weights. Step past it for this shape rather than offering it to every
        // newcomer in turn. With FNX_PF_DELTA_FOLD unset this answers true for every row, exactly as before.
        if (!relay::may_be_victim(fold_holds((size_t) vi))) { ++u; continue; }
        // only a clear win: the newcomer has to be wanted at least twice as much as the victim, and wanted at all.
        // The coldest of this shape failed, so the ones behind it are hotter and cannot pass either - stop here.
        if (heat[(size_t) ni] < heat[(size_t) vi] * 2ULL || heat[(size_t) ni] < 4ULL) {
            u = it->second.size();
            continue;
        }
        ++u;
        // Is the victim's seat still real? A lease that unmapped its bank left the address reserved, so the copy
        // would land nowhere with no error to see; an entry of -1 says the same thing about a row that is parked.
        // Either way this victim is skipped - the next coldest of its shape answers - and not one byte moves.
        if (!seat_real(c.at[(size_t) vi], ly.need)) continue;
        Pair pr;
        pr.ni = ni;
        pr.vi = vi;
        pr.off = relay_bytes;
        pr.file_src = from_file[(size_t) ni] != 0;
        if (pr.file_src) {
            if (file_picked >= file_ask) continue;   // this boundary's share of SSD reading is spent
            pr.foff = file_bytes;
            file_bytes += ly.need;
        }
        relay_bytes += ly.need;
        picked.push_back(pr);
        if (pr.file_src) ++file_picked;
        moved += heat[(size_t) ni];
        if (holds_slot((size_t) vi)) ++slot_victims;
    }
    if (picked.empty()) return;   // nothing worth trading this pass: leave the tally where it is

    // ---- Step 8z: the newcomers with no page-locked row come up out of the model's own mapping HERE, before anything
    //      is parked. The read is host-side only -- one pread when the bank ledger says a cut bank holds the row, and
    //      otherwise the cold pool's own three strided walks (l4_bank.hpp falling through to expert_fill.hpp, which is
    //      exactly what the idle refill does at l2_offload.cu's idle_fill) -- so no device waits on it, and the stop
    //      the re-lay costs the run stays what it was. A row the file cannot answer right now is dropped here, while
    //      not one byte, entry or table has moved; the tally is left where it was, so the next boundary asks again.
    //      The staging is page-locked for the same reason the victims' scratch is: it is what the copies read.
    static char* fstash = nullptr;
    static size_t fstash_bytes = 0;
    size_t file_pairs = file_picked;
    if (file_pairs) {
        if (fstash_bytes < file_bytes) {
            if (fstash) {
                cudaFreeHost(fstash);
                fstash = nullptr;
                fstash_bytes = 0;
            }
            if (cudaHostAlloc((void**) &fstash, file_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess)
                fstash = nullptr;
            if (!fstash) {
                say("no page-locked staging for the rows a re-lay would read out of the model's file");
                return;   // a boundary that trades half its pairs is a worse answer than one that trades none
            }
            fstash_bytes = file_bytes;
        }
        size_t cut_bad = 0;
        for (Pair& pr : picked) {
            if (!pr.file_src) continue;
            const Lay& ly = lay[(size_t)(pr.ni / NEXP)];
            const int layer = (int)(pr.ni / NEXP), expert = (int)(pr.ni % NEXP);
            size_t acc = 0;
            bool cut = true;
            for (int t = 0; t < NCARD && cut; ++t) {
                const CardW& cw = m.cards[(size_t) t];
                const std::size_t slice = ly.gs[(size_t) t] + ly.ds[(size_t) t];   // == this card's slot_bytes for the layer
                const ColdPool* cp =
                    (size_t) layer < cw.cold_pool.size() ? cw.cold_pool[(size_t) layer].get() : nullptr;
                std::string bank_why;
                if (!fnx::l4bank::fill_card(layer, (long long) expert, t, fstash + pr.foff + acc, slice, bank_why) &&
                    (!cp || !cp->geo.ok ||
                     !fnx::expert_fill::fill_row(cp->geo, (long long) expert, fstash + pr.foff + acc)))
                    cut = false;
                acc += slice;
            }
            if (!cut) { ++cut_bad; pr.off = (size_t) -1; }   // -1 marks it for the sweep below; nothing has moved
        }
        if (cut_bad) {
            say("a newcomer's row would not cut out of the model's file: those pairs wait for the next boundary");
            picked.erase(std::remove_if(picked.begin(), picked.end(),
                                        [](const Pair& pr) { return pr.off == (size_t) -1; }),
                         picked.end());
            file_pairs -= cut_bad;
            if (picked.empty()) return;
        }
    }

    // ---- Step 8z M3 column 4: the per-look twin of the picker's per-pair rule (l2_offload.cu:4045's "wanted at
    //      least twice as much"). A look whose whole trade would move the tier's covered share by less than
    //      FNX_L2_DYN_MIN_GAIN_PT (default 0.5 pt) is the arena changing its mind about a short turn, and the long
    //      Codex turn that follows pays for it in L2 misses. Nothing has moved at this point -- the pairs are picked,
    //      not parked -- so standing down costs no byte and no undo, exactly like the picker's own exit above.
    if (!picked.empty() && !fnx::l2dyn::gain_ok(fnx::l2dyn::shape_on(), since, moved, fnx::l2dyn::min_gain_pt())) {
        say("this look's pick would move the covered share by under the minimum gain: no re-lay this boundary");
        return;
    }

    // ---- stop the tier taking more picks for the victims' rows before anything else happens. park() moves nothing,
    //      so relayout() puts the maps back if the steps after it have to be given up.
    std::vector<int> victims(picked.size());
    for (size_t k = 0; k < picked.size(); ++k) victims[k] = picked[k].vi;
    if (!dec::park(victims.data(), victims.size())) {
        (void) dec::relayout();
        say("a pick map would not park the victims");
        return;
    }
    if (!dec::quiescent()) {
        // a round was already asked for; give its answer a moment, because its kernels read the rows chosen below
        bool drained = false;
        for (int attempt = 0; attempt < 25 && !drained; ++attempt) {
            drained = dec::quiescent();
            if (!drained) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (!drained) {
            (void) dec::relayout();
            say("a round the tier had already taken did not answer before the re-lay ran out of patience");
            return;
        }
    }
    for (int t = 0; t < NCARD; ++t) {
        OnDevice on_card(m.cards[(size_t) t].dev);
        if (!on_card.ok || cudaDeviceSynchronize() != cudaSuccess) {
            (void) dec::relayout();
            say("a card would not come to rest for a re-lay");
            return;
        }
    }
    {
        OnDevice on_tier(c.dev);
        if (!on_tier.ok || cudaDeviceSynchronize() != cudaSuccess) {
            (void) dec::relayout();
            say("the tier would not come to rest for a re-lay");
            return;
        }
    }
    const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();

    // how far the copies got. `filled` counts the pairs whose victim bytes really are sitting in the scratch - only
    // those may be restored from it, because the rest of the scratch is still whatever it was when it was allocated.
    // `done` counts the pairs whose trade finished end to end. Both are read only on the way out.
    size_t filled = 0, done = 0;

    // put back what the first `upto` pairs took: a newcomer's bytes are still in the row they moved into, and each
    // victim's bytes are still in the scratch, so an undo is two copies per pair and no table guesswork. Forward order
    // is right, since every pair owns a row of its own.
    //
    // The read-back has to ask what its SOURCE is. The row is the tier's arena - banked memory whose access is set to
    // the device only (l2_banks.cu:167-190) - so a CPU memcpy from it is not slow, it is a fault: the head of the
    // source range, inside libc's memcpy, on whichever thread tried. That is the SIGSEGV the 8010 run took three
    // times on 2026-12-17, always behind a failure exit after FNX_L2_DROP_HOST had made pr.wrote true (relay_picks'
    // own undo used to do exactly that with two plain memcpy lines), and always silent, because the undo ran before
    // the line naming the failure. So the arena's bytes come over the copy engine (the tier's context is open here,
    // and the same pairing is what every forward copy in this function uses), and only a source that is really host
    // memory - a page-locked row, or a lease's park block - is read by the CPU. put_back_route answers it.
    bool undo_held = false;    // a pair was left holding bytes no one can name
    size_t undo_stopped = 0;   // and which one
    const auto undo_after = [&](size_t upto) {
        undo_held = false;
        undo_stopped = 0;
        if (!stash) return;
        OnDevice on_undo(c.dev);
        for (size_t k = 0; k < upto && k < filled && k < picked.size(); ++k) {
            const Pair& pr = picked[k];
            const Lay& ly = lay[(size_t)(pr.ni / NEXP)];
            // Is the victim's seat still real? The pick checked it, and a bank lease cannot move the arena while this
            // function holds banks_lease_mu - so asking again is the invariant guard, not a fix for a known race. A
            // seat that is gone would address BOTH the read-back and the restore into memory the tier does not hold,
            // so the pair is left alone and named instead.
            const long long seat = c.at[(size_t) pr.vi];
            const relay::Decision how =
                relay::put_back_route(c.arena, c.bytes, seat, seat_real(seat, ly.need),
                                      seat >= 0 ? c.arena + (size_t) seat : nullptr);
            if (how.route == relay::Route::Skip) {
                undo_held = true;
                undo_stopped = k;
                if (how.why && *how.why) say(how.why);
                continue;
            }
            const char* row = c.arena + (size_t) seat;
            if (pr.wrote) {
                // one destination: the newcomer's bytes, from wherever they really are, back into a host row
                const auto put_back = [&](void* dst, const char* src, size_t n) {
                    if (!n) return true;
                    if (!dst) return false;
                    if (how.route == relay::Route::Dma) {
                        say("a row an undo had to read back lives on the tier, so the copy engine read it");
                        return cudaMemcpy(dst, (const void*) src, n, cudaMemcpyDeviceToHost) == cudaSuccess;
                    }
                    std::memcpy(dst, (const void*) src, n);
                    return true;
                };
                for (int t = 0; t < NCARD; ++t) {
                    CardW& cw = m.cards[(size_t) t];
                    const size_t gs = ly.gs[(size_t) t], ds = ly.ds[(size_t) t];
                    bool ok = put_back((void*) cw.cpu_host_gu[(size_t) pr.ni], row + ly.pre[(size_t) t], gs) &&
                              put_back((void*) cw.cpu_host_dn[(size_t) pr.ni], row + ly.pre[(size_t) t] + gs, ds);
                    if (!ok) {
                        undo_held = true;
                        undo_stopped = k;
                        return;
                    }
                }
            }
            if (cudaMemcpy(c.arena + (size_t) seat, stash + pr.off, ly.need, cudaMemcpyHostToDevice) != cudaSuccess) {
                undo_held = true;
                undo_stopped = k;
                return;
            }
        }
    };
    // give a re-lay up. The reason goes out FIRST, because the undo is the step that used to die: a reason printed
    // afterwards never got printed, which is why all three crashes left nothing but the dry-run's line behind.
    const auto refuse = [&](const char* why) {
        say(why);
        undo_after(picked.size());
        if (undo_held) {
            say("an undo stopped before every pair was put back: a row it could not read is left where it landed");
            // which pair, once: off_forever stops this policy for the run right after this, so it can never repeat
            std::fprintf(stderr, "fnx: l2: dyn: swap: off: the undo stopped at pair %zu of %zu%c", undo_stopped,
                         picked.size(), 10);
        }
        (void) dec::relayout();
        off_forever = true;
    };

    // ---- the tier's context for every byte below: its own memory on one side, the cards' page-locked rows on the
    //      other, which is the pairing step 0 measured (both kinds of block, mapped and mapped|portable).
    std::string fail;
    {
        OnDevice on_tier(c.dev);
        if (!on_tier.ok) {
            (void) dec::relayout();
            say("the tier's context would not open for a re-lay");
            return;
        }
        if (verify && !dseg && cudaMalloc((void**) &dseg, sizeof(Seg)) != cudaSuccess) dseg = nullptr;
        if (verify && !dfold && cudaMalloc((void**) &dfold, 2 * sizeof(unsigned long long)) != cudaSuccess) dfold = nullptr;
        if (verify && (!dseg || !dfold)) {
            (void) dec::relayout();
            say("no room on the tier to fold the bytes FNX_L2_DYN_VERIFY asked for");
            return;
        }
        if (stash_bytes < relay_bytes) {
            if (stash) {
                cudaFreeHost(stash);
                stash = nullptr;
                stash_bytes = 0;
            }
            if (cudaHostAlloc((void**) &stash, relay_bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) stash = nullptr;
            if (!stash) {
                (void) dec::relayout();
                say("no page-locked scratch for the victims' rows");
                return;
            }
            stash_bytes = relay_bytes;
        }

        // the newcomer's host rows, in the order the arena holds them: card 0's gate|up and down, then card 1's
        const auto host_pieces = [&](int i, const Lay& ly, std::vector<Piece>& out) {
            out.clear();
            for (int t = 0; t < NCARD; ++t) {
                const CardW& cw = m.cards[(size_t) t];
                if ((size_t) i >= cw.cpu_host_gu.size() || (size_t) i >= cw.cpu_host_dn.size()) return false;
                const char* g = cw.cpu_host_gu[(size_t) i];
                const char* d = cw.cpu_host_dn[(size_t) i];
                const size_t gs = ly.gs[(size_t) t], ds = ly.ds[(size_t) t];
                if (!g || !d) return false;
                if (d == g + gs) out.push_back({g, gs + ds});
                else {
                    out.push_back({g, gs});
                    out.push_back({d, ds});
                }
            }
            return !out.empty();
        };
        std::vector<unsigned long long> vsum(picked.size(), 0), vxor(picked.size(), 0);
        for (size_t k = 0; k < picked.size() && fail.empty(); ++k) {
            const Pair& pr = picked[k];
            const Lay& ly = lay[(size_t)(pr.ni / NEXP)];
            // the seat the copies go through, asked once more for the reason the pick asked it: a bank handed back
            // mid-pass would take the write silently, and a seat of -1 would land both copies outside the arena
            if (!seat_real(c.at[(size_t) pr.vi], ly.need)) {
                fail = "a victim's arena row stopped being real before a byte landed on it";
                break;
            }
            const char* row = c.arena + (size_t) c.at[(size_t) pr.vi];
            if (verify) {
                if (!arena_fold(c.arena, (unsigned long long)(row - c.arena), ly.need, dseg, dfold, vsum[k], vxor[k])) {
                    fail = "the tier would not fold a victim's row before the copy";
                    break;
                }
                if (!c.dropped) {
                    std::vector<Piece> hp;
                    if (!host_pieces(pr.vi, ly, hp)) {
                        fail = "a victim's host rows are not there to check the arena against";
                        break;
                    }
                    unsigned long long s2 = 0, x2 = 0;
                    host_fold(hp, s2, x2);
                    if (s2 != vsum[k] || x2 != vxor[k]) {
                        fail = "a victim's arena row and its host copy disagree before a byte moved";
                        break;
                    }
                }
            }
            // out of the way first: the newcomer's RAM row is about to hold the victim, so the victim needs a place
            if (cudaMemcpy(stash + pr.off, row, ly.need, cudaMemcpyDeviceToHost) != cudaSuccess) {
                fail = "a victim's arena row would not come down into the scratch";
                break;
            }
            ++filled;
            // and the newcomer in. A classic one comes up per card, at the offset that card's slice sits at inside the
            // row. A Step 8z one has no page-locked row at all: the staging above already laid its cards' slices down
            // in exactly this order, at exactly these widths, so the row goes up whole out of what the file answered.
            if (pr.file_src) {
                if (cudaMemcpy((char*) row, fstash + pr.foff, ly.need, cudaMemcpyHostToDevice) != cudaSuccess)
                    fail = "a newcomer's row out of the model's file would not go up into the arena";
            } else {
                for (int t = 0; t < NCARD; ++t) {
                    const CardW& cw = m.cards[(size_t) t];
                    const size_t gs = ly.gs[(size_t) t], ds = ly.ds[(size_t) t];
                    const char* g = cw.cpu_host_gu[(size_t) pr.ni];
                    const char* d = cw.cpu_host_dn[(size_t) pr.ni];
                    char* dst = (char*) (row + ly.pre[(size_t) t]);
                    bool ok = d == g + gs ? cudaMemcpy(dst, g, gs + ds, cudaMemcpyHostToDevice) == cudaSuccess
                                          : (cudaMemcpy(dst, g, gs, cudaMemcpyHostToDevice) == cudaSuccess &&
                                             cudaMemcpy(dst + gs, d, ds, cudaMemcpyHostToDevice) == cudaSuccess);
                    if (!ok) {
                        fail = "a newcomer's page-locked rows would not go up into the arena";
                        break;
                    }
                }
            }
            if (!fail.empty()) break;
            if (verify) {
                unsigned long long s1 = 0, x1 = 0;
                std::vector<Piece> hp;
                // what the row is supposed to hold, from whichever source it came: the staging the file answered, or
                // the page-locked rows this run is keeping beside the arena
                bool pieces = true;
                if (pr.file_src) hp.push_back({fstash + pr.foff, ly.need});
                else pieces = host_pieces(pr.ni, ly, hp);
                if (!arena_fold(c.arena, (unsigned long long)(row - c.arena), ly.need, dseg, dfold, s1, x1) || !pieces) {
                    fail = "the tier would not fold the row a newcomer moved into";
                    break;
                }
                unsigned long long s2 = 0, x2 = 0;
                host_fold(hp, s2, x2);
                if (s1 != s2 || x1 != x2) {
                    fail = "a newcomer's arena row is not the bytes its page-locked rows hold";
                    break;
                }
            }
            // the trade itself, and the only place host RAM is written: the victim takes over the row the newcomer
            // leaves behind. With the RAM copies still in place (FNX_L2_DROP_HOST=0) there is nothing to hand over.
            // A Step 8z pair hands over nothing either, and for the mirror-image reason: there is no newcomer RAM row
            // for the victim to take, because a zero boot never made one. The victim's bytes are the model's own file's
            // bytes, which is where every cold row of this run comes from anyway -- so it is dropped clean, no write
            // back, and `wrote` stays false: an undo of this pair has only the arena side to put back.
            if (c.dropped && !pr.file_src) {
                for (int t = 0; t < NCARD; ++t) {
                    CardW& cw = m.cards[(size_t) t];
                    const size_t gs = ly.gs[(size_t) t], ds = ly.ds[(size_t) t];
                    const char* src = stash + pr.off + ly.pre[(size_t) t];
                    std::memcpy((void*) cw.cpu_host_gu[(size_t) pr.ni], src, gs);
                    std::memcpy((void*) cw.cpu_host_dn[(size_t) pr.ni], src + gs, ds);
                }
                picked[k].wrote = true;
                if (verify) {
                    std::vector<Piece> hp;
                    if (!host_pieces(pr.ni, ly, hp)) {
                        fail = "a victim's new host rows are not there to fold";
                        break;
                    }
                    unsigned long long s2 = 0, x2 = 0;
                    host_fold(hp, s2, x2);
                    if (s2 != vsum[k] || x2 != vxor[k]) {
                        fail = "the row a victim took over is not the bytes its arena row held";
                        break;
                    }
                }
            }
            ++done;
        }
        if (!fail.empty()) {
            refuse(fail.c_str());
            return;
        }
    }

    // ---- publish the six card tables. Down, rebuilt, up: the base address never changes, so model.cpp's cached
    //      rows, every captured graph and both host mirrors keep reading the same arrays (sec.9.11). Only a run that
    //      gave its RAM back has anything to hand over - with FNX_L2_DROP_HOST=0 the victims keep the copies they
    //      already owned, so their rows and mirrors are already right and stay exactly as they are.
    std::vector<std::vector<const char*>> g0((size_t) NCARD), d0((size_t) NCARD), h0((size_t) NCARD), k0((size_t) NCARD);
    std::vector<std::vector<const char*>> g1((size_t) NCARD), d1((size_t) NCARD), h1((size_t) NCARD), k1((size_t) NCARD);
    const auto tbl = [&](int t, int w) -> const char** {
        const CardW& cw = m.cards[(size_t) t];
        switch (w) {
            case 0: return (const char**) cw.ec.ep_gu;
            case 1: return (const char**) cw.ec.ep_dn;
            case 2: return (const char**) cw.ec.host_gu;
            default: return (const char**) cw.ec.host_dn;
        }
    };
    size_t pushed_cards = 0;
    if (c.dropped) {
        bool bad = false;
        for (int t = 0; t < NCARD && !bad; ++t) {
            const CardW& cw = m.cards[(size_t) t];
            OnDevice on_card(cw.dev);
            if (!on_card.ok) {
                bad = true;
                break;
            }
            for (int w = 0; w < 4; ++w) {
                std::vector<const char*>& dst = w == 0 ? g0[(size_t) t] : w == 1 ? d0[(size_t) t] : w == 2 ? h0[(size_t) t] : k0[(size_t) t];
                dst.assign(nidx, nullptr);
                if (cudaMemcpy(dst.data(), (void*) tbl(t, w), nidx * sizeof(void*), cudaMemcpyDeviceToHost) != cudaSuccess) {
                    bad = true;
                    break;
                }
            }
        }
        if (bad) {
            refuse("a card's expert tables would not come down for the re-lay");
            return;
        }
        // and the slots once more, immediately before the rows are written: a decode round may have moved one while
        // the bytes were crossing, and sec.9.9 turns on exactly that number
        for (int t = 0; t < NCARD && !bad; ++t) {
            const CardW& cw = m.cards[(size_t) t];
            std::vector<int> fresh(nidx, -1);
            OnDevice on_card(cw.dev);
            if (!on_card.ok || cudaMemcpy(fresh.data(), cw.ec.slot_of, nidx * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) {
                bad = true;
                break;
            }
            slot[(size_t) t].swap(fresh);
        }
        if (bad) {
            refuse("a card's first-tier slots moved while the bytes were crossing");
            return;
        }
        for (int t = 0; t < NCARD && !bad; ++t) {
            g1[(size_t) t] = g0[(size_t) t];
            d1[(size_t) t] = d0[(size_t) t];
            h1[(size_t) t] = h0[(size_t) t];
            k1[(size_t) t] = k0[(size_t) t];
            for (const Pair& pr : picked) {
                const size_t ip = (size_t) pr.ni, iv = (size_t) pr.vi;
                const char* mg = h0[(size_t) t][ip];
                const char* md = k0[(size_t) t][ip];
                if (pr.file_src) {
                    // Step 8z: there is nothing to hand over. The newcomer never had an entry in these tables (a zero
                    // boot leaves them null for every expert it did not page-lock -- src/zero_boot.hpp's last
                    // paragraph is the rule a null here means "not answerable out of RAM"), and its victim has no RAM
                    // row to receive either, because its bytes are the model's file's bytes. Both sides therefore go
                    // to the answer they already had, the tier's own map follows them through relayout() below, and a
                    // host reader of the victim falls back to the cold pool exactly as it does for any other cold row.
                    h1[(size_t) t][iv] = nullptr;
                    k1[(size_t) t][iv] = nullptr;
                    if (slot[(size_t) t][iv] < 0) {
                        g1[(size_t) t][iv] = nullptr;
                        d1[(size_t) t][iv] = nullptr;
                    }
                    continue;
                }
                if (!mg || !md) {   // the newcomer's RAM row went missing mid-pass: trade nothing for this card
                    bad = true;
                    break;
                }
                // and the row has to be ours to hand over. While a bank lease answers this newcomer from L3, mg / md
                // name the lease's held block, and the entry itself is the lease's to hand back (l2_banks.cu:1543-1544
                // recorded the address of the entry, not of the row). Adopting them would put memory the lease may
                // let go under a row the victim reads, and leave the lease handing back an entry that now names the
                // victim. Refused here - before one table row was written - rather than published and undone. The
                // pick above excludes parked newcomers as well; this is the same rule asked where it has to hold
                // whatever the pick decided, which is the moment the pointer actually changes hands.
                if (!relay::may_hand_over_row(banks::holds_row(pr.ni))) {
                    bad = true;
                    break;
                }
                h1[(size_t) t][iv] = mg;
                k1[(size_t) t][iv] = md;
                // sec.9.9: a victim that holds a first-tier slot keeps that slot's expert pointer, because the slot -
                // not the RAM row - is what its cards read now. Only one without a slot follows the copy.
                if (slot[(size_t) t][iv] < 0) {
                    g1[(size_t) t][iv] = mg;
                    d1[(size_t) t][iv] = md;
                }
                h1[(size_t) t][ip] = nullptr;
                k1[(size_t) t][ip] = nullptr;
                if (slot[(size_t) t][ip] < 0) {
                    g1[(size_t) t][ip] = nullptr;
                    d1[(size_t) t][ip] = nullptr;
                }
            }
        }
        if (bad) {
            refuse("a re-lay's new table rows could not be built");
            return;
        }
        // up, and only once every card's rows are ready: a half-published card would answer a pick from a row its
        // mirror does not point at. A card that refused goes back to exactly what was read a moment ago.
        bool up_bad = false;
        for (int t = 0; t < NCARD && !up_bad; ++t) {
            CardW& cw = m.cards[(size_t) t];
            OnDevice on_card(cw.dev);
            if (!on_card.ok) {
                up_bad = true;
                break;
            }
            bool ok = true;
            for (int w = 0; w < 4 && ok; ++w) {
                const std::vector<const char*>& src = w == 0 ? g1[(size_t) t] : w == 1 ? d1[(size_t) t] : w == 2 ? h1[(size_t) t] : k1[(size_t) t];
                ok = cudaMemcpy((void*) tbl(t, w), src.data(), nidx * sizeof(void*), cudaMemcpyHostToDevice) == cudaSuccess;
            }
            if (!ok) up_bad = true;
            if (!up_bad) ++pushed_cards;
        }
        if (up_bad) {
            for (int t = 0; t <= (int) pushed_cards && t < NCARD; ++t) {
                CardW& cw = m.cards[(size_t) t];
                OnDevice on_card(cw.dev);
                if (!on_card.ok) continue;
                for (int w = 0; w < 4; ++w) {
                    const std::vector<const char*>& src = w == 0 ? g0[(size_t) t] : w == 1 ? d0[(size_t) t] : w == 2 ? h0[(size_t) t] : k0[(size_t) t];
                    (void) cudaMemcpy((void*) tbl(t, w), src.data(), nidx * sizeof(void*), cudaMemcpyHostToDevice);
                }
            }
            refuse("a card would not take the re-lay's new table rows");
            return;
        }
        // every card reads the new rows on both sides now, so the host mirrors may follow them (the same four names
        // drop_host() republished, in the same order: the victim first, then the newcomer's side going null)
        for (int t = 0; t < NCARD; ++t) {
            CardW& cw = m.cards[(size_t) t];
            for (const Pair& pr : picked) {
                const size_t ip = (size_t) pr.ni, iv = (size_t) pr.vi;
                cw.ec_host_gu[iv] = h0[(size_t) t][ip];
                cw.ec_host_dn[iv] = k0[(size_t) t][ip];
                cw.ec_host_gu[ip] = nullptr;
                cw.ec_host_dn[ip] = nullptr;
                cw.cpu_host_gu[iv] = cw.cpu_host_gu[ip];
                cw.cpu_host_dn[iv] = cw.cpu_host_dn[ip];
                cw.cpu_host_gu[ip] = nullptr;
                cw.cpu_host_dn[ip] = nullptr;
            }
        }
    }

    // ---- and the tier's own map of it: the same 1-for-1, one row moving from one entry to the other. `experts` and
    //      `dropped_experts` keep their startup values on purpose - a re-lay trades an entry for an entry, so neither
    //      count moves and the startup log stays what it said.
    for (size_t k = 0; k < picked.size(); ++k) {
        const size_t ip = (size_t) picked[k].ni, iv = (size_t) picked[k].vi;
        const long long row = c.at[iv];
        c.at[ip] = row;
        c.at[iv] = -1;
        if (c.dropped_entry.size() == nidx) {
            c.dropped_entry[ip] = c.dropped ? 1 : 0;
            c.dropped_entry[iv] = 0;
        }
    }
    if (!dec::relayout()) {
        say("the tables over the moved rows would not go back up");
        off_forever = true;
        return;
    }

    // The timing is the stop the run paid, so say which part of it read the file: a Step 8z pair's bytes came off the
    // SSD into page-locked staging before the tier was parked, and the milliseconds printed here are what was left.
    if (file_pairs)
        std::fprintf(stderr,
                     "fnx: l2: dyn: swap: %zu pairs (%zu with a first-tier slot, %zu out of the model's file) in %.1f ms, "
                     "+%llu picks est (%.1f%% -> %.1f%%), verify=%s\n",
                     picked.size(), slot_victims, file_pairs, seconds_since(t0) * 1000.0, moved,
                     100.0 * (double) covered / (double) since, 100.0 * (double) (covered + moved) / (double) since,
                     verify ? "ok" : "off");
    else
        std::fprintf(stderr,
                     "fnx: l2: dyn: swap: %zu pairs (%zu with a first-tier slot) in %.1f ms, +%llu picks est (%.1f%% -> "
                     "%.1f%%), verify=%s\n",
                     picked.size(), slot_victims, seconds_since(t0) * 1000.0, moved,
                     100.0 * (double) covered / (double) since, 100.0 * (double) (covered + moved) / (double) since,
                     verify ? "ok" : "off");
    last = cum;

    // The same seat fill the 2Q boundary drives, for the run where FNX_L2_2Q is off and this policy owns the tier:
    // a few of the hottest rows the tier does not hold, into mapped memory nobody claimed, at the standstill this
    // re-lay already reached. Nothing parked means nothing to do, so a run that never demoted never gets here.
    if (banks::rows_out() > 0) {
        const long long rows_cap = q2::refill_cap("FNX_L2_BANK_REFILL_ROWS", 4, 64);
        const long long mib_cap = q2::refill_cap("FNX_L2_BANK_REFILL_MIB", 96, 1024);
        if (rows_cap > 0 && mib_cap > 0) banks::refill_parked(m, (int) rows_cap, mib_cap * (long long) MIB);
    }
    // ... and the seats that own nobody, which rows_out() does not count (Phase O1). A re-lay that stopped early -
    // no pair worth a victim, the file share spent - still reached this standstill, and the seats are still there.
    {
        const long long rows_cap = q2::refill_cap("FNX_L2_BANK_REFILL_ROWS", 4, 64);
        const long long mib_cap = q2::refill_cap("FNX_L2_BANK_REFILL_MIB", 96, 1024);
        if (rows_cap > 0 && mib_cap > 0)
            fill_empty_seats(m, nullptr, (int) rows_cap, mib_cap * (long long) MIB, "pass boundary");
    }
}


// FNX_ZERO_BOOT's idle refill for this tier (src/l2_offload.hpp). A zero boot reserves the arena, its banks and the
// tables over them and writes none of the bytes, so the rows have to arrive afterwards -- and which 128 MiB of the
// tier a picture lease can take back is decided by the order they arrive in. So the row this takes is the hottest
// expert the residency profile still has no arena row for, and the place it takes is the first seat at or above the
// cursor whose whole span sits inside live banks (src/l2_fill_order.hpp): rows packed from offset 0 upwards land in
// the banks a demote is slowest to hand back, and the empty tail is what gets lent.
//
// Nothing moves unless the run stands still. The banks' lease is taken under the same mutex relay_picks() trades
// under, and refused while any demote holds a bank; the tier's own worker and both cards' host workers have to answer
// idle exactly as commit() checks them. One row at a time, at most `max_rows`, and the tables over whatever got
// seated go up once at the end -- relayout() reads at[] as the truth, so a row becomes real when its bytes are in the
// arena and its entry is set, in that order. A row that cannot be seated is left where the profile has it, so the
// next quiet boundary tries the same expert again instead of letting a colder one buy its seat.
//
// Off, with the tier down, or at a boundary somebody else is using: it answers 0 and touches nothing, which is what
// keeps a run without FNX_ZERO_BOOT exactly the run it always was.
int idle_fill(Model& m, int max_rows) {
    static const bool on = fnx::zero_boot() && env_int("FNX_ZERO_BOOT_HYDRATE", 1) != 0;
    if (!on || max_rows <= 0) return 0;
    Ctx& c = ctx_mutable();
    const size_t nidx = (size_t) NL * NEXP;
    if (!c.ok || !c.arena || !c.bytes || c.at.size() != nidx || c.expert_bytes.size() != (size_t) NL) return 0;

    // One line the first time anyone asks, because h_zb1 waited 30 s idle and the log could not tell an armed refill
    // that had found nothing to do from a refill that never started.
    static bool said_armed = false;
    if (!said_armed) {
        said_armed = true;
        // The seat order and the candidate order are two different things, and the old line named only the first --
        // which is what let a desk read "from offset 0 upwards" as "the rows arrive in file order". They do not: the
        // SEATS are taken from the arena's offset 0 upwards (the banks a demote is slowest to hand back), while the
        // ROWS put into them are walked in the order the next two lines say. Step 8z B-4 makes that second order a
        // knob (FNX_L2_INIT_HOT), so the line has to name it or the log stops describing the run.
        std::fprintf(stderr, "fnx: l2: card %d idle refill armed: rows laid down from offset 0 upwards, %s; "
                             "candidates walked %s\n",
                     c.dev,
                     banks::want_mib() > 0 ? "one bank at a time, so the hot experts sit in the banks a demote is slowest to take back"
                                           : "the whole arena as one bank (FNX_L2_BANK_MIB off)",
                     l2_init_hot() != 0 ? "hottest first (FNX_L2_INIT_HOT)" : "in plain seat order (FNX_L2_INIT_HOT=0)");
    }

    // The quiet gate, in the order the two trading policies already use: the mutex drains a trade in flight, the lease
    // count says a demote is still holding room the picture worker asked for, and the two worker pairs say no weight
    // is being read. It never waits -- a caller that is not idle simply tries again at the next boundary.
    std::lock_guard<std::mutex> relay_lock(banks_lease_mu);
    if (banks_lease.load(std::memory_order_acquire) > 0) return 0;
    if (!dec::quiescent() || !dec::host_idle()) return 0;
    const OnDevice on_tier(c.dev);
    if (!on_tier.ok) return 0;

    // The width the demote's ledger counts in. With FNX_L2_BANK_MIB off span_live() answers for the arena as one
    // whole, and one bank is the same walk, so both cases share it.
    const long long ask = banks::want_mib();
    const size_t bank_bytes = ask > 0 ? (size_t) ask * MIB : c.bytes;

    // Which layers this tick may seat at all: every card's slice of the row has to be answerable from the model's own
    // file, at exactly the width the arena row was sized for. cold_pool[] is the geometry the loader cut these rows
    // from (src/model.cpp:2501-2523); a layer it left null, or a row that disagrees with the pool's slot or with the
    // arena's own sum for the layer, is left where it is. The same three checks the pools were accepted on, restated
    // here against the arena, because the two sizes come from different places and a row that is one byte off is a
    // wrong expert rather than a small one.
    std::vector<char> layer_ok((size_t) NL, 0);
    for (int l = 0; l < NL; ++l) {
        size_t sum = 0;
        bool can = true;
        for (int t = 0; t < NCARD && can; ++t) {
            const CardW& cw = m.cards[(size_t) t];
            const int p = cw.ec.pool_of[l];
            if (p < 0 || p >= EC_POOLS || !cw.ec.slot_bytes[p]) { can = false; break; }
            const ColdPool* cp = (size_t) l < cw.cold_pool.size() ? cw.cold_pool[(size_t) l].get() : nullptr;
            if (!cp || !cp->geo.ok) { can = false; break; }
            const fnx::expert_fill::RowGeo& rg = cp->geo;
            if (rg.gs != cw.L[(size_t) l].gu_e_stride || rg.gs + rg.ds != cw.ec.slot_bytes[p] || cw.ec.dn_off[p] != rg.gs) {
                can = false;
                break;
            }
            sum += cw.ec.slot_bytes[p];
        }
        if (can && sum && sum == c.expert_bytes[(size_t) l]) layer_ok[(size_t) l] = 1;
        // The same layer, described to the bank fill: eight numbers and two names, taken off the model rather than off
        // the pool, and refused once here if the row a bank would answer is not this arena's row. Off, note_layer()
        // returns on its first line and no layer is described at all.
        fnx::l4bank::note_layer(m, l);
    }

    // The profile's order and the split between the two tiers, both worked out ONCE a process by l1_plan() above:
    // Model::score is the residency plan's own heat, the order expert-routes.bin was read in (model.cpp:1832-1840),
    // hottest first. The scan cursor belongs to the whole process, not to the tick, so a tick that ran into a wall
    // resumes at the hot end of what is still missing. Which rows the cards' own cache (L1) owns, and is therefore
    // no use to the arena, is the same plan the two l2: dyn paths now ask: the seats each pool holds, spent in that
    // hot order, are the set the loader fills a VRAM cache with, so the split is fixed before a byte is read and
    // does not drift with what the refill happens to have seated so far. k_zb1 filled all 2,672 arena seats from the
    // top of the order and every one of them was a row the cards' 11,200 seats already answered; the band this arena
    // exists to hold was nowhere, and the decode ran at 17.4 tok/s. Cards that disagree about the layout, or a model
    // with no VRAM cache (no seats), leave the plan empty: the scan then admits every row as it did before, which is
    // right for both -- one has no plan to trust, the other nothing above it that would answer the row.
    static size_t scan = 0;
    const L1Plan& plan = l1_plan(m, c.dev);
    // FNX_L2_INIT_HOT=0 (Step 8z B-4): the same rows in plain seat order. plan.order IS the identity walk with the
    // residency heat laid over it (l1_plan above builds it that way), so sorting a copy back is the same walk with
    // the heat taken off and nothing else changed. The first-tier exclusion below stays in force in BOTH modes: it
    // names which tier answers a row, and 4506786ee is the record of what the arena pays when it is not consulted.
    static const bool init_hot = l2_init_hot() != 0;
    static std::vector<int> seat_order;
    if (!init_hot && seat_order.size() != plan.order.size()) {
        seat_order = plan.order;
        std::sort(seat_order.begin(), seat_order.end());
    }
    const std::vector<int>& order = init_hot ? plan.order : seat_order;
    const bool owns_any = plan.usable && plan.owned != 0;
    static bool said_split = false;
    if (!said_split) {
        said_split = true;
        std::fprintf(stderr,
                     "fnx: l2: card %d idle refill: %zu of %zu rows are the cards' own seats and are left to them, "
                     "the arena takes the overflow band below\n",
                     c.dev, plan.owned, nidx);
        if (plan.named)
            std::fprintf(stderr,
                         "fnx: l2: card %d idle refill: %zu of those rows are a graduation's organs, and the tier "
                         "leaves them out as well\n",
                         c.dev, plan.named);
    }

    // Where the next row goes: past the deepest row the arena already holds, including the rows a demote parked and
    // left counting (l2_fill_order.hpp's high_water), because writing over one of those would overwrite an expert
    // somebody still owns.
    size_t cursor = fnx::l2fill::high_water(c.at.data(), nidx, [](size_t i) -> size_t {
        const Ctx& k = ctx();
        const size_t l = i / (size_t) NEXP;
        return l < k.expert_bytes.size() ? k.expert_bytes[l] : 0;
    });

    std::vector<char> buf;   // one row, cut out of the file card slice by card slice
    int placed = 0;
    bool no_room = false, walked_all = false, copy_bad = false;
    static bool said_room = false, said_cut = false;
    for (int step = 0; step < max_rows; ++step) {
        int i = -1;
        while (scan < order.size()) {
            const int cand = order[scan];
            ++scan;
            if (c.at[(size_t) cand] >= 0) continue;              // the arena already answers this one
            if (!layer_ok[(size_t) (cand / NEXP)]) continue;     // no file row of this shape: leave it out
            if (owns_any && plan_holds_row(plan, (size_t) cand)) continue;   // the cards answer this one already:
                                                                             // a second copy buys the arena nothing
            i = cand;
            break;
        }
        if (i < 0) { walked_all = true; scan = 0; break; }       // the whole profile walked: start over next tick

        const size_t need = c.expert_bytes[(size_t) (i / NEXP)];
        const fnx::l2fill::Seat seat =
            fnx::l2fill::first_seat(cursor, need, c.bytes, bank_bytes, [](size_t off, size_t n) { return banks::span_live(off, n); });
        if (!seat.placed) {
            // Nothing mapped is left for a row this wide, at or after the cursor. Put the candidate back where it
            // was: a promote may hand a bank of the arena back before the next boundary, and the hot expert must not
            // lose its turn to a colder one that happens to be narrower.
            no_room = true;
            if (scan) --scan;
            break;
        }

        if (buf.size() < need) buf.resize(need);
        size_t acc = 0;
        bool built = true;
        for (int t = 0; t < NCARD; ++t) {
            const CardW& cw = m.cards[(size_t) t];
            const ColdPool* cp = cw.cold_pool[(size_t) (i / NEXP)].get();
            const int layer = (int) (i / NEXP), expert = (int) (i % NEXP);
            const std::size_t slice = (std::size_t) cw.ec.slot_bytes[cw.ec.pool_of[i / NEXP]];
            // Step 4b: the arena row is being assembled card slice by card slice, so this is where a bank row takes over
            // -- one pread of the row behind the whole arena, gathered into this card's slice, instead of three strided
            // walks out of the model's mapping. A refusal anywhere in that decision falls through to the cold pool's own
            // geometry, which is the read this run has always done; the gather and the pool's slicing are the same bytes
            // (tools/l4_bank_fill_test.cpp is the proof of that, byte for byte).
            std::string bank_why;
            if (!fnx::l4bank::fill_card(layer, expert, t, buf.data() + acc, slice, bank_why) &&
                !fnx::expert_fill::fill_row(cp->geo, (long long) expert, buf.data() + acc)) { built = false; break; }
            acc += slice;
        }
        if (!built) {
            if (!said_cut) {
                said_cut = true;
                std::fprintf(stderr, "fnx: l2: card %d idle refill: layer %d expert %d would not cut out of the file, so the refill lets it "
                                     "go and answers it from its pool instead\n", c.dev, i / NEXP, i % NEXP);
            }
            continue;
        }
        if (cudaMemcpy(c.arena + seat.off, buf.data(), need, cudaMemcpyHostToDevice) != cudaSuccess) {
            // Half a row is a wrong expert, so the entry stays empty and the next boundary asks again. The bytes the
            // copy did write are unread: nothing has published the seat yet.
            copy_bad = true;
            if (scan) --scan;
            break;
        }

        // The bytes are in the arena, so the row may be published: at[] first, and the tables over it in one round
        // after the loop.
        c.at[(size_t) i] = (long long) seat.off;
        ++c.experts;
        c.moved += need;
        cursor = seat.off + need;
        ++placed;
    }

    // Step 8z Phase O1 (2): the cursor only ever walks FORWARD, so a hole behind it -- a bank a promote handed back
    // as an empty seat, or a span whose parked record went stale -- is not this loop's to fill, and nothing else
    // ever filled it either. Same safe budget as the parked refill the two point policies use, asked at the same
    // standstill this tick already reached, and it never touches the cursor or c.moved: the untouched tail a card's
    // own demotion writes into stays exactly where demote_room says it is.
    {
        const long long rows_cap = q2::refill_cap("FNX_L2_BANK_REFILL_ROWS", 4, 64);
        const long long mib_cap = q2::refill_cap("FNX_L2_BANK_REFILL_MIB", 96, 1024);
        if (rows_cap > 0 && mib_cap > 0)
            fill_empty_seats(m, nullptr, (int) rows_cap, mib_cap * (long long) MIB, "idle refill");
    }

    static long long placed_total = 0, said_at = 0;
    static bool said_none = false;
    constexpr long long IDLE_FILL_LOG_ROWS = 256;   // a line every this many rows, so a quiet hour stays quiet
    if (!placed) {
        if (no_room && !said_room) {
            said_room = true;
            std::fprintf(stderr, "fnx: l2: card %d idle refill: no mapped span is left at offset %zu of %.2f GiB, so it waits for a "
                                 "promote to hand a bank back\n", c.dev, cursor, (double) c.bytes / GIB);
        }
        if (copy_bad) std::fprintf(stderr, "fnx: l2: card %d idle refill: the card would not take a row at offset %zu, so the row waits for "
                                           "the next quiet boundary\n", c.dev, cursor);
        if (walked_all && !said_none) {
            said_none = true;
            size_t empty = 0;
            for (size_t k = 0; k < nidx; ++k)
                if (c.at[k] < 0) ++empty;
            std::fprintf(stderr, "fnx: l2: card %d idle refill: the profile is walked and %zu of its experts still have no arena row "
                                 "(their rows come from the pool, one expert at a time, when a request fires one)\n", c.dev, empty);
        }
        return 0;
    }

    fnx::l4bank::say_if_moved("idle fill");   // off: one test; on: at most one line every five seconds that something moved
    c.demote_room = c.bytes > c.moved ? c.bytes - c.moved : 0;   // the room a picture lease may take, and nothing else moved it
    if (!dec::relayout()) {
        std::fprintf(stderr, "fnx: l2: card %d idle refill: %d rows are in the arena but the tables over them did not go up; they follow "
                             "at the next quiet boundary\n", c.dev, placed);
    }
    placed_total += placed;
    if (said_at == 0 || placed_total >= said_at + IDLE_FILL_LOG_ROWS) {
        said_at = placed_total;
        std::fprintf(stderr, "fnx: l2: card %d idle refill: %lld of its %zu experts seated (%.2f GiB of %.2f, %d %zu MiB bank(s) of that "
                             "still free)\n", c.dev, placed_total, nidx, (double) c.moved / GIB, (double) c.bytes / GIB,
                     (int) (c.demote_room / (bank_bytes ? bank_bytes : 1)), bank_bytes / MIB);
    }
    return placed;
}

}  // namespace l2
}  // namespace fnx
