// engine/src/split/src/l2_defer.hpp - the tier's OWN later asks, so its reservation is a promise and not a moment.
//
// What was wrong, measured rather than guessed (logs/tmp/s8z_gen_m3_systest_report.md sec.6-2, boot block of
// grow_state_8010/strata-tp.log at :41899-:41901):
//   * l2_offload.cu's setup() sized the arena and its streamed slots against `expert_budget_gib(total, free,
//     reserve)`, so "free minus reserve" was a statement about ONE MOMENT, printed as if it held for the process.
//   * Everything the tier wires after that line asked the card without ever looking at the reservation:
//       - l2_pf.cu: its run table (:949), its NCARD x 2 x PF_PIPE_MAX expert maps (:959), the difference fold's
//         store + basis + four entry tables (:1240-:1268), and one chunk's row buffers in alloc_rows() (:589-:640).
//       - l2_dec.cu's open() (engine.cu:888): blob / xq / gu / part (:775-:778), one expert table pair per card (:824),
//         the per-card batch windows (:889-:892), plus the three folded-window tables (:214-:216).
//       - l2_offload.cu's own lazy asks: a 1 MiB probe scratch (:3401) and a verify Seg pair (:4321-:4322).
//     Every one of those is a halve-and-retry loop that stops when the DRIVER says no - never when the reservation
//     does. That is how a boot printing "1.50 GiB kept" ended up answering Codex with **1,174 MiB** free: 362 MiB
//     under the floor scripts/prod_8010_ctl.sh's GROW_FREE_MIB_FLOOR (= FNX_L2_EXTERNAL_RESERVE_GIB 1.50) demands,
//     and the online growth loop has been declining to distil ever since (grow_loop.log, same box).
//
// The contract, in two tiers:
//   tier 1 - the reservation itself: fnx::l2res' answer (the operator's FNX_L2_RESERVE_GIB, the outside holder's
//            FNX_L2_EXTERNAL_RESERVE_GIB, 10 % of the card). Unchanged, still one formula in one header.
//   tier 2 - the deferred demand, in two halves with DIFFERENT enforcement, because they are different kinds of ask:
//            (i) the asks that are not negotiable AT BOOT - the fold's room, the run tables, the decode window, the
//                probe scratch, and ONE prompt chunk's row buffers - are SUMMED and taken out of the arena's envelope
//                up front, so a tier that reserved room for itself does not find the arena standing on it. A runtime
//                margin rides along for cublasLt, its algorithm caches and CUDA graph pools, which grow with the
//                first passes and stop when the engine stopped counting;
//            (ii) what stays negotiable is the asking DOWN below that chunk (alloc_rows() halves a chunk the card
//                will not take) and the streamed slots' widening - both BOUNDED by l2_pf.cu's TierRoom, which
//                refuses anything that would bring the card under tier 1. A tier that gets a smaller chunk or a
//                narrower slot answers with a smaller chunk; it never answers by eating the growth loop's floor.
//
// Why the chunk moved into (i) the hard way (grow_state_8010/strata-tp.log:44713-:44745, stage 4146e11e): with the
// chunk priced but NOT reserved, the boot spent 0.43 GiB of named asks between the arena line and its own
// `reserve: settled` receipt (fold 0.253 + tables 0.003 + decode 0.007 + chunk 0.167), landed 1.66 GiB free against
// the 1.50 GiB it had promised, and left 0.16 GiB of that promise for the asks that come AFTER it. So the receipt
// was true for one moment and false for the next pass, exactly the mistake tier 2 was written to end - and the pass
// that followed died at prefill.cu:735 `hc read: out of memory`, a checkpoint that can report no allocation of its
// own because pf_hc_read() (:687-:735) asks the card for nothing: what it signed was a refusal from earlier.
// (Line numbers are this tree's: the checkpoint that printed it stood at :726 in the tree that booted stage 4146e11e.)
//
// So the number that must hold at every moment of the process's life is
//     free_bytes - ask_bytes >= reserve
// which is fnx::l2res::fits() -- the same predicate the streamed-slot widening already uses (l2_pf.cu:630). This
// header makes the rest of the tier's asks answer to it too, and prints the arithmetic once.
//
// Host-only and pure: every sum below is a function of its arguments, and each consumer hands in sizes IT owns (the
// accessor and alloc_rows() share one row_bytes_at() inside l2_pf.cu, so an estimate and the allocation it estimates
// cannot drift apart). Only margin_gib() / contract_on() read the environment.
//
// classic is not part of this. contract_on() is false whenever FNX_ZERO_BOOT is off, so a shipping classic run keeps
// the envelope, the bytes and the log line byte for byte as every build before this one had them.
#pragma once

#include <cmath>   // delta_apply.hpp's fmaf lanes: this header has to compile for a plain-C++ desk test too
#include "delta_apply.hpp"   // the three fold entry tables, so their sizeof is said once (l2_pf.cu's fold_setup)
#include "env.hpp"
#include "zero_boot.hpp"

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>

namespace fnx {
namespace l2defer {

constexpr double kGib = 1024.0 * 1024.0 * 1024.0;

// The runtime's share of the surprise: a cublasLt handle, its algorithm cache and the graph pools a captured pass
// leaves behind all grow after the engine stopped counting bytes. 2 % of the card, never under 0.20 GiB and never
// over 0.75 GiB. The 5070's measured gap between "481 MiB of unlabelled growth" and the named parts of it is what
// this band has to cover; a 24 GB card gets 0.48 GiB of it, an 8 GB card the 0.20 GiB floor.
constexpr double kMinMarginGib = 0.20;
constexpr double kMarginShare = 0.02;
constexpr double kMaxMarginGib = 0.75;

// stage_envelope()'s own floor: an arena under 2 GiB turns the tier off. The cut never takes the envelope below
// it, so when a card cannot pay both the reservation and its own later asks, the reservation is what gives - and
// line() says that out loud instead of letting the boot look like it kept a floor it did not keep.
constexpr double kMinEnvelopeGib = 2.0;

inline double gib_of(std::size_t bytes) { return (double) bytes / kGib; }

inline bool word_is_auto(const char* s) { return s && ((std::strcmp(s, "auto") == 0) || (std::strcmp(s, "AUTO") == 0)); }

// FNX_L2_DEFER_MARGIN_GIB: unset or "auto" answers the share above; a number is the operator's own margin and 0
// means "count the named parts only". A value that does not parse answers the formula, like every other auto knob.
inline double margin_auto_gib(double tier_total_gib) {
    double v = kMarginShare * (tier_total_gib > 0.0 ? tier_total_gib : 0.0);
    if (v < kMinMarginGib) v = kMinMarginGib;
    if (v > kMaxMarginGib) v = kMaxMarginGib;
    return v;
}

inline double margin_gib(double tier_total_gib) {
    try {
        const double x = env_num("FNX_L2_DEFER_MARGIN_GIB", -1.0);
        return x >= 0.0 ? x : margin_auto_gib(tier_total_gib);
    } catch (const std::exception&) {
        return margin_auto_gib(tier_total_gib);
    }
}

// FNX_L2_DEFER_CONTRACT: the one-second retreat. 1 = reserve the named later asks and hold every negotiable ask
// above tier 1; 0 = the byte-for-byte behaviour of the build before this one. Only a zero boot can turn it on, so
// the classic 8010's environment - where the name does not exist - changes nothing at all.
inline bool contract_on() {
    if (!fnx::zero_boot()) return false;
    try {
        return env_int("FNX_L2_DEFER_CONTRACT", 1) != 0;
    } catch (const std::exception&) {
        return true;
    }
}

// ---------------------------------------------------------------- the sums, in one place
//
// Every consumer hands in the sizes it owns; the SHAPE of each ask lives here, so the number l2_offload.cu cuts the
// arena against and the bytes the same file's later cudaMalloc lines reach cannot drift apart -- and Gate S's G4
// grades the same functions rather than a copy of them.

// l2_pf.cu fold_setup() (:1240-:1268): the knob is the WHOLE base + basis reservation (delta_fold.hpp:116-122 says
// 128 means 64 + 64), and the four entry tables ride with it, one seat per row of the model.
inline std::size_t fold_tables_bytes(std::size_t nrow) {
    return nrow * (sizeof(DeltaTab) + 1 + sizeof(DeltaChanTab) + sizeof(DeltaPlaneTab));
}

inline std::size_t fold_bytes(std::size_t knob_b, std::size_t nrow) { return knob_b + fold_tables_bytes(nrow); }

// l2_pf.cu's own expert table (:949) and its NCARD x 2 x PF_PIPE_MAX expert maps (:959). The maps are device-side
// pointer arrays: one char* per row of the model, per card, per gate|up / down, per pipeline lane.
inline std::size_t table_bytes(std::size_t nrow, int ncard, int lanes) {
    return nrow * sizeof(int) + (std::size_t) ncard * 2 * (std::size_t) (lanes > 0 ? lanes : 0) * (nrow * sizeof(char*));
}

// One MoE window's float half: the swiglu gate|up answer and the down GEMM's accumulator. l2_dec.cu's shared window
// (:775-:778) and its per-card batch windows (:889-:892) ask for exactly this twice over.
inline std::size_t window_bytes(std::size_t rows, std::size_t ffs, std::size_t n_vals) {
    return rows * 2 * ffs * sizeof(float) + rows * n_vals * sizeof(float);
}

// l2_dec.cu's open() as a whole: one shared window, one expert table pair per card, and (FNX_L2_DEC_BATCH defaults
// on) one more window per card. `blob_b` / `xq_b` / `fold_one_b` come from the caller because the structs they price
// live in that file; the multipliers -- which is the part that has to agree with open()'s allocation pattern -- do
// not. The folded-window tables are asked for once for the shared path and once per batch card (:215-:217).
inline std::size_t dec_bytes(std::size_t blob_b, std::size_t xq_b, std::size_t rows, std::size_t ffs,
                             std::size_t n_vals, std::size_t nrow, int ncard, bool batch, std::size_t fold_one_b,
                             bool fold_armed) {
    if (ncard <= 0) return 0;
    const std::size_t one = blob_b + xq_b + window_bytes(rows, ffs, n_vals);
    std::size_t total = one + (std::size_t) ncard * 2 * (nrow * sizeof(char*));
    if (batch) total += (std::size_t) ncard * one;
    if (fold_armed) total += (std::size_t) (1 + (batch ? ncard : 0)) * fold_one_b;
    return total;
}

// l2_pf.cu's alloc_rows() (:589-:645) as ONE sum: one prompt chunk of `rows` rows, TOPK picks each, on a model with
// `n_vals` channels and a `ffs`-wide routed-expert slice per card. This is the shape and nothing else is guessed:
// row_ask() calls it, so the number the arena's envelope is cut against cannot drift from the bytes that reach the
// card, and Gate S grades the same function instead of a copy of it. `job_seat_b` is one BigJob and `pf_job` the
// rows per job -- both live in l2_pf.cu, so they come in as arguments; `q8_seat_b` is one q8_1 row of n_vals.
inline std::size_t chunk_bytes(std::size_t rows, std::size_t topk, std::size_t n_vals, std::size_t ffs, int ring,
                               int xring, int add_bytes, std::size_t nexp, int ncard, std::size_t pf_job,
                               std::size_t job_seat_b, std::size_t q8_seat_b) {
    if (rows == 0 || topk == 0 || n_vals == 0 || ffs == 0 || xring <= 0) return 0;
    const std::size_t P = rows * topk;
    const std::size_t xin = (rows * n_vals * 2) > (rows * q8_seat_b) ? (rows * n_vals * 2) : (rows * q8_seat_b);
    const std::size_t part = P * n_vals * sizeof(float);
    const std::size_t gu = P * 2 * ffs * sizeof(float);
    const std::size_t h16 = P * ffs * sizeof(short);   // __half is 2 bytes on either side of the compile
    const std::size_t pairs = P * (sizeof(int) + sizeof(float));
    const std::size_t small = nexp * sizeof(int) * 2 + sizeof(int);
    const std::size_t jobs = (std::size_t) 2 * (((P / (pf_job ? pf_job : 1)) + nexp) * (job_seat_b ? job_seat_b : 1));
    const std::size_t vec = (std::size_t) (ring > 0 ? ring : 0) * (std::size_t) (ncard > 0 ? ncard : 0) * rows *
                            n_vals * (std::size_t) (add_bytes > 0 ? add_bytes : 4);
    return part + gu + h16 + (xin + pairs) * (std::size_t) xring + small + jobs + vec;
}

// How much room a streamed-slot WIDENING may ask for (l2_pf.cu split_slots :693-:712). The replacement buffer is
// taken BEFORE the old envelope is freed -- that is what keeps the reservation measured against a tier that still
// holds both -- so the ask is the WHOLE new envelope, not the delta. Measuring the room against the delta asks the
// DRIVER for a buffer this card could never hold: 2.17 GiB of envelope over 0.16 GiB of room above the floor, which
// is what the 2027-01-01 8010 boot did, and a refused cudaMalloc leaves cudaErrorMemoryAllocation in the thread's
// last-error slot for the next cudaGetLastError() checkpoint to sign (prefill.cu:735, "hc read").
inline std::size_t widen_room_bytes(std::size_t free_b, std::size_t keep_b, std::size_t env_b) {
    const std::size_t held = keep_b + env_b;
    return free_b > held ? free_b - held : 0;
}

// What the tier will ask after its arena is cut. `reserved_gib` is the whole of it -- the named parts, ONE prompt
// chunk, and the runtime margin -- and it is what the envelope loses. `rows_b` is kept as its own field so the boot
// line can name the chunk separately: 0.16 GiB of the 0.43 GiB the 8010 spent after printing its reservation was
// that chunk, and it is the part that had been left out.
struct Demand {
    std::size_t fold_b = 0;    // l2_pf.cu fold_setup() (:1240-:1268): bases + basis vectors + the four entry tables
    std::size_t table_b = 0;   // l2_pf.cu (:949 / :959): the tier's own run table and its NCARD x 2 x PF_PIPE_MAX expert maps
    std::size_t dec_b = 0;     // l2_dec.cu open() (:775-:892): blob / xq / gu / part, one table pair per card, the batch windows, the fold tables
    std::size_t misc_b = 0;    // l2_offload.cu: the probe scratch and the verify pair
    std::size_t rows_b = 0;    // l2_pf.cu alloc_rows() at the chunk it asks for: the first pass always asks for it
    double margin_gib = 0.0;
    double reserved_gib = 0.0;   // what the envelope loses
    bool assumed_rows = false;   // true when FNX_PF_ROWS was unset and the engine's default chunk was assumed
};

inline Demand demand(double tier_total_gib, std::size_t fold_b, std::size_t table_b, std::size_t dec_b,
                     std::size_t misc_b, std::size_t rows_b = 0, bool assumed_rows = false) {
    Demand d;
    d.fold_b = fold_b;
    d.table_b = table_b;
    d.dec_b = dec_b;
    d.misc_b = misc_b;
    d.rows_b = rows_b;
    d.margin_gib = margin_gib(tier_total_gib);
    d.reserved_gib = gib_of(fold_b + table_b + dec_b + misc_b + rows_b) + d.margin_gib;
    d.assumed_rows = assumed_rows;
    return d;
}

// The envelope the arena and its streamed slots may spend. `budget` is expert_budget_gib()'s answer (free, the
// FNX_VRAM_PCT cap and tier 1's reservation already held back). With the contract off this is exactly `budget`.
inline double envelope_after(double budget_gib, const Demand& d, bool on) {
    if (!on || budget_gib <= 0.0) return budget_gib;
    const double left = budget_gib - d.reserved_gib;
    if (left >= kMinEnvelopeGib) return left;
    return budget_gib > kMinEnvelopeGib ? kMinEnvelopeGib : budget_gib;
}

// true when the cut stopped at the envelope floor: this card cannot keep tier 1 AND pay its own named asks.
inline bool overdrawn(double budget_gib, const Demand& d, bool on) {
    return on && budget_gib > kMinEnvelopeGib && budget_gib - d.reserved_gib < kMinEnvelopeGib;
}

// The number the systest re-reads with nvidia-smi: free minus the envelope the boot spent, minus everything it
// asked afterwards. With the contract on and an honest estimate this is >= the reservation.
inline double free_after_envelope(double free_gib, double envelope_gib, const Demand& d) {
    const double left = free_gib - envelope_gib - d.reserved_gib;
    return left > 0.0 ? left : 0.0;
}

// One line, printed only when the contract is on. It names the outside floor, each deferred part, the margin, the
// chunk that rides with them, what the arena and its slots get, and what stays free when all of it has landed.
// The argument order IS the sentence: the live grow boot of stage c4aece7d printed every number one slot to the left
// of the label it belongs to (grow_state_8010/strata-tp.log:44767 -- "one prompt chunk 0.23 GiB, runtime margin 9.11
// GiB ... 9.76 of the 1.50 GiB envelope and 0.16 GiB is still free") because the chunk's placeholder went into the
// text while its argument stayed last. snprintf counts placeholders, not labels, and no -Wformat said anything at any
// call site, so Gate S phase 12 reads the printed numbers back against the values production holds.
inline std::string line(double tier_total_gib, double free_gib, double reserve_gib, double budget_before,
                        double envelope_after_gib, const Demand& d, bool drew) {
    char buf[700];
    std::snprintf(buf, sizeof(buf),
                  "fnx: l2: reserve: two-tier contract: %.2f GiB of %.1f stays free for whoever is outside, and this"
                  " tier reserves %.2f GiB of its own later asks (difference %.2f + its tables %.3f + its decode"
                  " window %.3f + its probe %.3f + one prompt chunk %.2f GiB, runtime margin %.2f GiB), so the arena"
                  " and its slots take %.2f of the %.2f GiB envelope and %.2f GiB is still free when those asks land;"
                  " a smaller chunk and a narrower slot stay bounded above the floor by the same guard%s%s",
                  reserve_gib, tier_total_gib, d.reserved_gib, gib_of(d.fold_b), gib_of(d.table_b), gib_of(d.dec_b),
                  gib_of(d.misc_b), gib_of(d.rows_b), d.margin_gib, envelope_after_gib, budget_before,
                  free_after_envelope(free_gib, envelope_after_gib, d),
                  d.assumed_rows ? " (at FNX_PF_ROWS' default chunk, the knob was not named)" : "",
                  drew ? " -- this card cannot pay both: 2.00 GiB of envelope keeps the tier alive and the kept room"
                         " is what gives"
                       : "");
    return std::string(buf);
}

}  // namespace l2defer
}  // namespace fnx
