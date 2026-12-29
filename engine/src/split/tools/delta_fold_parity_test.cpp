// Step 3a's arithmetic and its bookkeeping, on the CPU alone (docs/step3_delta_fold_design.md 2 and 6).
//
// What this proves, in order:
//   1. the knobs - FNX_PF_DELTA_FOLD / _RANK / _MIB, off by default, clamped, and only ever exactly "1" for on;
//   2. the channel map - the two bands of the two cards cover the row a delta was measured over exactly once, no
//      channel twice and none missed, at the gate|up boundary and at the gate|up-to-down boundary, on a shape as
//      wide as the real model's rows (4,915,200 channels) and on a shape small enough to walk in a millisecond;
//   3. the base check - l2_naturalize.hpp's gather_card turned inside out (delta_fold.hpp's wide_crc) reproduces the
//      CRC-64/XZ of the wide row it was gathered from, byte for byte, and one flipped byte anywhere in any card's
//      copy changes the answer;
//   4. f16 - da_h2f answers every one of the 65,536 half patterns the way the IEEE layout says, including zero,
//      subnormals, infinities and quiet NaNs, because the tier's activation rows are half precision and a rounding
//      here is a wrong weight nobody can see;
//   5. the addition itself - a zero difference writes nothing at all (the base's answer stays bit for bit what it
//      was), and a non-zero one lands within the fp64 oracle's error bars, on rank 1, 4 and 8, on both bands, on
//      both cards, with the fp32 lane-tree reference agreeing with the fp64 sum to within the tolerance a float
//      dot product of this width can promise;
//   6. the registry - rank over the cap, a basis of another width, a digest that is not the 16 hex characters of a
//      CRC-64/XZ, a base row nobody named, a coefficient that is not a number and a reach a float cannot hold are
//      each refused with the reason named, and a refusal leaves the row answering "no delta" rather than half-noted;
//   7. the undo and the mark - forget_row honours the generation the way l2_evac_book.hpp does, and mark_unusable
//      turns a row that wrote a value that is not a number into a whole row without inventing a delta for it;
//   8. DELTA_BASE_RO - where the tier puts a base when it has to make room: after a streamed slot, before the
//      model's own overflow rows, not counted as an outsider's, and only ever claimed by name.
//   9. the flag a plan asks every row - row_folds() says "whole" for a table fold_setup() never sized, which is the
//      state FNX_PF_DELTA_FOLD=0 leaves the tier in.  Reading the vector itself there is a walk off its end, and the
//      first warm prompt pays for it (run/20261222-013741: every OFF run segfaulted before /health).
//  11. the composition, said twice - delta_decode.hpp's row-at-a-time low-rank compose (Step 2b, the seat path)
//      and delta_apply.hpp's band arithmetic (Step 3a, what k_delta_apply repeats) answer the same float for the
//      same channel, or one model would score one row two ways;
//  12. the Step 3b-1 ledger of *streamed* rows -- FNX_PF_DELTA_FOLD_SRC.  A row that keeps streaming can still be
//      added at the output, and the asset that says so is parsed here: an unknown key, a missing base=, a digest
//      that is not 16 lowercase hex, a row outside the model, and a tag with no coefficients are each refused with
//      what is wrong, and a row that parses lands in the ledger at the flattened number the tier plans by.
//  13. whose figures a pass prints -- SwapPass / FoldPass in pf_pass_stats.hpp.  run/20261222-074007/s3bon:158-172
//      printed the warm pass's "swap 0 delta / 10310 whole for 21115 of 21115 MiB" and "no_entry 10310" on three
//      requests that streamed nothing, because those figures were the plan's state instead of the pass's answer.
//      A fresh bundle answers zero for every number the line prints, the bundle the previous pass filled keeps its
//      own, and a refusal lands in the slot the line reads it from.
//  14. the masked half (Step 3b-2) -- an ACTIVE_CHAN_DELTA added onto the GEMM's answer instead of composed into a
//      row.  The bank's channel list is registered once and turned inside out (delta_apply.hpp's DeltaChanTab), and
//      this checks the three things only a bit list can get wrong: which entries of that list belong to one band row
//      (da_chan_span's two binary searches against a walk over the mask, on every row of every band of every card),
//      that a masked channel lands at the answer of its own row and nowhere else, and that the answer is the same
//      float delta_decode.hpp's active_chan_compose_row would have multiplied -- to the bit, in fp64.  The refusals
//      are here too: a mask cut for another width, a list naming nothing, padding bits past the row's width, a
//      count that is not the mask's, a value that is not a number, and a reach a float cannot add onto a weight.
//  5c. the plane (Step 3b') -- a BITPLANE_SLICE added onto the GEMM's answer instead of composed into a row.  A bit
//      of an integer split has no value until its index names one (src/bank128.hpp's delta record, read back by
//      delta_decode.hpp's plane_unit_of_index), so the tab this half reads is a bit list plus one number: the unit.
//      Proven here: every set bit lands at the answer of its own row and no other row's, the answer is the one
//      delta_decode.hpp would have multiplied had it built the whole row first (to the bit, in fp64), a slice cut
//      over a narrower row than the band reads adds nothing past that row's last channel, and a plane with no bits
//      set writes nothing at all.  The refusals are here too: a bit width cut for another row, a plane outside the
//      32 an integer has, a unit of zero or of not-a-number, a reach a float cannot add onto a weight.
//  15. a ledger of all three addable tags at once -- a LOWRANK_DELTA row, an ACTIVE_CHAN_DELTA row and a
//      BITPLANE_SLICE row beside each other, each carrying the payload width its own tag means, a dense mask refused
//      because folding it would ship more than streaming it, and a whole-row tag refused because a difference is the
//      only thing a streamed row may be answered with.  (src_tag_ok is the one place that answers which tags.)
//  16. handing the ledger back while the process is still answering (Step 8b-3) -- clear_all() gives the rows, the
//      basis registry and the channel lists back together, counts() answers how many rows carry a difference and how
//      many of those carry a value at all, and the trap that makes the clear load-bearing is proven in both
//      directions: add_basis() dedupes on (src, rank, chans), so a re-distilled bank at a path this process has
//      already read keeps the vectors it replaced until the ledger is handed back.
//  10. who sizes the ledger, and when - a boot naturalizes its organs at the quiescent boundary, before its first
//      prompt pass has run plan() and before the tier has run fold_setup(), so the writer of the first row has to
//      size the table itself (delta_fold.hpp:464 ensure_rows).  The real boot said "row 24564 is outside a ledger of
//      0 rows" for both low-rank rows and then streamed them whole (run/20261222-022247/s3aon/strata-tp.log:155-156).
//
//  17. the same addition over a *decode* window (Step 8b-5) - the arithmetic is one thing and is already proven, so
//      what this section holds still is the three figures that differ on that path: a compact row numbering, the
//      window's own job record layout, and an activation the fold has to copy for itself. Plus the two rows that
//      must not move: one nothing was agreed for, and one whose coefficients are all zero.
//
//  18. the moment that window is opened (Step 8b-5b) - it is opened at engine.cu:888, inside the per-card loop,
//      while the tier that owns the difference is wired later by engine.cu:1107/1141 -> prefill.cu:1348 ->
//      l2_pf.cu:865-872.  Step 8b-5 asked the tier's own `fold_armed()` at that point, so a fold-armed boot opened
//      the worker with the fold off, never allocated the window's three tables, and answered fired: 240 beside
//      dec_fired: 0 (logs/tmp/s8b12_online/run.json).  What is pinned here is the arm's only input -- the three
//      knobs -- asked in the order the engine asks them, with no fold_setup(), no plan and no ledger yet in the
//      process; and the shape it is asked for, FF 640 cut into two cards of 320 over the model's 2,560 answer rows
//      (strata-tp.log:93,98's `ff_slice=320`), whose band must be exactly that slice wide and that tall.
//
// Exit 0 when all pass; each failure printed.
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <unistd.h>
#include <sys/wait.h>

#include "bank128.hpp"
#include "delta_apply.hpp"
#include "delta_decode.hpp"
#include "delta_fold.hpp"
#include "env.hpp"              // Step 8b-5b: the same env_int() l2_dec.cu reads FNX_PF_DELTA_FOLD_DEC with
#include "l2_evac_book.hpp"     // ... and FNX_PF_DELTA_SWAP, the ledger a difference was written down in
#include "pf_pass_stats.hpp"
#include "l2_bank_class.hpp"
#include "l2_naturalize.hpp"

namespace dfold = fnx::deltafold;
namespace nat = fnx::nat;
namespace evac = fnx::l2::evac;
using fnx::DeltaBand;
using fnx::DeltaTab;
using fnx::DeltaChanTab;
using fnx::DeltaPlaneTab;

namespace ddec = fnx::delta;

static int fails = 0, checks = 0;

static void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++fails;
        std::printf("FAIL: %s\n", what);
    }
}

static void check(bool ok, const std::string& what) { check(ok, what.c_str()); }

// A geometry: one model's row width, split over NCARD cards. gu and down are described here as f32 blocks (4 bytes
// a value, 32 values to a block) so the byte arithmetic and the channel arithmetic agree and a mistake shows up as
// a coverage hole rather than as a format nobody can follow.
struct Shape {
    int ffn = 0, n_in = 0;
    std::vector<nat::CardGeo> cards;
    nat::WideGeo geo;

    bool build(const std::vector<std::pair<int, int>>& slices, std::string& err) {
        cards.clear();
        for (size_t k = 0; k < slices.size(); ++k) {
            nat::CardGeo c;
            c.ff0 = slices[k].first;
            c.ff1 = slices[k].second;
            c.gu_row_bytes = (std::size_t) n_in * 4u;
            c.gu_n_in = (std::size_t) n_in;
            c.dn_n_out = (std::size_t) n_in;   // down maps the FF width back to the model's width
            c.dn_type_bytes = 32u * 4u;
            c.gu_stride = 2 * (std::size_t) (c.ff1 - c.ff0) * c.gu_row_bytes;
            c.dn_stride = c.dn_n_out * (((std::size_t) (c.ff1 - c.ff0) / 32u) * c.dn_type_bytes);
            cards.push_back(c);
        }
        return nat::wide_geometry(cards.data(), (int) cards.size(), geo, err);
    }
};

// ------------------------------------------------------------------ 2. the channel map
//
// Every element of every band of every card, mapped into the row. Each channel has to come out exactly once: once
// is what makes the tier's two GEMMs and two additions equal one full row, twice is a channel counted twice, and
// never is a channel that silently keeps the base's answer.
static void cover(const Shape& sh, const char* tag) {
    std::vector<unsigned int> seen(sh.geo.chans, 0);
    bool bad = false;
    long long mapped = 0;
    for (int t = 0; t < (int) sh.cards.size(); ++t) {
        for (int which = 0; which < 2; ++which) {
            DeltaBand b;
            std::string err;
            const bool ok = which ? dfold::band_dn(sh.geo, t, b, err) : dfold::band_gu(sh.geo, t, b, err);
            check(ok, std::string(tag) + ": band " + std::to_string(which) + " of card " + std::to_string(t) +
                          (ok ? " maps" : " refused: " + err));
            if (!ok) {
                bad = true;
                continue;
            }
            check(b.ncols == (which ? (long long) (sh.cards[(size_t) t].ff1 - sh.cards[(size_t) t].ff0)
                                    : (long long) sh.n_in),
                  std::string(tag) + ": band " + std::to_string(which) + " of card " + std::to_string(t) +
                      " is " + std::to_string(b.ncols) + " columns wide");
            for (long long r = 0; r < b.rows_out; ++r)
                for (long long c = 0; c < b.ncols; ++c) {
                    const long long w = fnx::da_wide(b, r, c);
                    if (w < 0 || (std::size_t) w >= sh.geo.chans) {
                        bad = true;
                        continue;
                    }
                    if (++seen[(std::size_t) w] != 1u) bad = true;
                    ++mapped;
                }
        }
    }
    check(!bad, std::string(tag) + ": the bands tile the row once, and only once");
    check(mapped == (long long) sh.geo.chans,
          std::string(tag) + ": " + std::to_string(mapped) + " band elements for " + std::to_string(sh.geo.chans) +
              " channels");
    for (std::size_t c = 0; c < seen.size(); ++c)
        if (seen[c] != 1u) {
            check(false, std::string(tag) + ": channel " + std::to_string(c) + " is covered " +
                             std::to_string(seen[c]) + " times");
            break;
        }
}

// ------------------------------------------------------------------ 3. the base's bytes, checked
//
// The tier is about to answer with bytes it already holds. The bank promises they are the base this difference was
// measured over, and the promise is a CRC over the row as the bank holds it - wide, in card order, gate rows then
// up rows then down. What the tier holds is each card's seat, which l2_naturalize.hpp:445 builds out of the wide
// row. So the check is that gather turned inside out, and it has to land on the same number: one flipped byte in
// any card's copy, anywhere, and the answer changes.
static void base_check(const Shape& sh, const char* tag) {
    std::vector<unsigned char> wide(sh.geo.bytes);
    unsigned long long x = 0x9e3779b97f4a7c15ull;
    for (std::size_t i = 0; i < wide.size(); ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        wide[i] = (unsigned char) (x >> 21);
    }
    const std::size_t n = sh.cards.size();
    std::vector<std::vector<unsigned char>> seat(n);
    for (std::size_t t = 0; t < n; ++t) {
        seat[t].assign(sh.cards[t].gu_stride + sh.cards[t].dn_stride, 0);
        std::string gerr;
        check(nat::gather_card(sh.geo, (int) t, wide.data(), wide.size(), seat[t].data(), seat[t].size(), gerr),
              std::string(tag) + ": card " + std::to_string(t) + " gathers its slice" +
                  (gerr.empty() ? "" : ": " + gerr));
    }
    std::vector<const char*> g(n), d(n);
    for (std::size_t t = 0; t < n; ++t) {
        g[t] = (const char*) seat[t].data();
        d[t] = (const char*) seat[t].data() + sh.cards[t].gu_stride;
    }
    unsigned long long got = 0;
    std::string cerr;
    check(dfold::wide_crc(sh.geo, g.data(), d.data(), sh.cards[0].gu_stride, sh.cards[0].dn_stride, got, cerr),
          std::string(tag) + ": the seats walk back to the row" + (cerr.empty() ? "" : ": " + cerr));
    check(got == fnx::bank128::crc64_xz(wide.data(), wide.size(), 0),
          std::string(tag) + ": and the walk answers the row's own check value");
    // one byte, in the last card's down half: the part a check that stopped at gate|up would never see
    const std::size_t last = seat[n - 1].size() - 1;
    seat[n - 1][last] = (unsigned char) (seat[n - 1][last] ^ 0x80u);
    unsigned long long changed = 0;
    check(dfold::wide_crc(sh.geo, g.data(), d.data(), sh.cards[0].gu_stride, sh.cards[0].dn_stride, changed, cerr) &&
              changed != got,
          std::string(tag) + ": a byte changed at the end of the last card changes the check");
    seat[n - 1][last] = (unsigned char) (seat[n - 1][last] ^ 0x80u);
    // and a seat that is not exactly the slice, refused rather than half walked
    nat::WideGeo broken = sh.geo;
    broken.cards[0].gu_stride += 8;
    unsigned long long skipped = 0;
    check(!dfold::wide_crc(broken, g.data(), d.data(), sh.cards[0].gu_stride, sh.cards[0].dn_stride, skipped, cerr),
          "a seat with padding in it is refused, not quietly walked past");
}

// ------------------------------------------------------------------ 4. half precision, exactly
static void half_check() {
    // da_h2f against the layout the IEEE says, for all 65,536 patterns. Built from frexp/ldexp rather than from
    // another half converter, so the two cannot share a mistake.
    long long mismatch = 0, nan_ok = 0;
    for (unsigned int h = 0; h < 65536u; ++h) {
        const unsigned int sgn = (h >> 15) & 1u;
        const unsigned int e = (h >> 10) & 0x1Fu;
        const unsigned int f = h & 0x3FFu;
        double want;
        if (e == 0u)
            want = (double) f * std::ldexp(1.0, -24);
        else if (e == 31u)
            want = f ? std::numeric_limits<double>::quiet_NaN() : std::numeric_limits<double>::infinity();
        else
            want = (1.0 + (double) f / 1024.0) * std::ldexp(1.0, (int) e - 15);
        if (sgn) want = -want;
        const float got = fnx::da_h2f((unsigned short) h);
        if (e == 31u && f) {
            if (!std::isnan(got)) ++mismatch;
            else ++nan_ok;
            continue;
        }
        float w = (float) want;
        if (std::memcmp(&w, &got, sizeof(w)) != 0) ++mismatch;
    }
    check(mismatch == 0, "da_h2f answers all 65,536 half patterns exactly");
    check(nan_ok == 2046, "and every NaN pattern stays a NaN");   // 1023 payloads, two signs
}

// A value an f16 row can hold without rounding: k/16 for |k| <= 16 is 11 bits at most, so the bits below are what
// the tier would have stored, with no converter of its own to agree with.
static unsigned short h16_of(int k) {
    if (k == 0) return 0;
    const unsigned int sgn = k < 0 ? 0x8000u : 0u;
    const double v = (double) (k < 0 ? -k : k) / 16.0;
    int exp = 0;
    // frexp answers m * 2^exp with m in [0.5, 1); a half holds 1.f * 2^(e-15), so the significand has to be doubled
    // and the exponent pulled back by one. Getting that wrong by one is what made an f16 row disagree with the float
    // row it was supposed to hold.
    const double mant = std::frexp(v, &exp);
    const unsigned int biased = (unsigned int) (exp + 14);
    const unsigned int f = (unsigned int) std::llround(mant * 2048.0) - 1024u;
    if (biased <= 0) return (unsigned short) sgn;
    return (unsigned short) (sgn | (biased << 10) | (f & 0x3FFu));
}

// ------------------------------------------------------------------ 5. the addition
//
// One band, one expert, one row: what the difference is, what the activation is, and what comes out. Compared
// three ways: the fp32 lane-tree reference the kernel's arithmetic is written to match, the fp64 oracle, and what
// a run through the same figures twice gives (which has to be the same twice, or "deterministic" is a word nobody
// can test).
static void add_check(const Shape& sh, int which, int card, int rank, const char* tag) {
    DeltaBand b;
    std::string err;
    const bool ok = which ? dfold::band_dn(sh.geo, card, b, err) : dfold::band_gu(sh.geo, card, b, err);
    if (!ok) {
        check(false, std::string(tag) + ": band refused: " + err);
        return;
    }
    const std::size_t chans = sh.geo.chans;
    std::vector<float> basis((std::size_t) rank * chans);
    unsigned long long x = 0x1234567887654321ull + (unsigned long long) rank * 7919ull + (unsigned long long) which;
    auto rnd = [&]() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return (float) (((double) (x >> 11) / 9007199254740992.0) * 2.0 - 1.0);
    };
    for (std::size_t i = 0; i < basis.size(); ++i) basis[i] = rnd() * 0.01f;

    DeltaTab t;
    t.basis = basis.data();
    t.chans = (long long) chans;
    t.rank = rank;
    t.ok = 1;
    for (int j = 0; j < rank; ++j) t.coef[j] = rnd() * 0.2f;

    const int tokens = 3;
    std::vector<float> xrow((std::size_t) tokens * (std::size_t) b.ncols);
    std::vector<unsigned short> hrow((std::size_t) tokens * (std::size_t) b.ncols);
    for (std::size_t i = 0; i < xrow.size(); ++i) {
        const int k = (int) ((i * 37u + 11u) % 33u) - 16;   // exact in f16, and every row is different
        xrow[i] = (float) k / 16.0f;
        hrow[i] = h16_of(k);
    }
    const long long out_stride = b.rows_out;
    std::vector<float> out((std::size_t) tokens * (std::size_t) out_stride, 0.f);
    b.x = xrow.data();
    b.x_f16 = 0;
    b.x_stride = b.ncols;
    b.x_col0 = 0;
    b.out = out.data();
    b.out_stride = out_stride;

    // the zero case first: a difference of nothing may not move a bit of what the base answered
    DeltaTab z = t;
    for (int j = 0; j < rank; ++j) z.coef[j] = 0.f;
    bool zero_exact = true;
    for (long long r = 0; r < b.rows_out; ++r)
        for (int p = 0; p < tokens; ++p)
            if (fnx::da_row_token(b, z, r, p) != 0.0f) zero_exact = false;
    check(zero_exact, std::string(tag) + ": a difference of nothing writes nothing at all");

    // the fp32 reference against the fp64 oracle, over every row of the band
    double se = 0.0, ref2 = 0.0, orc2 = 0.0, dot = 0.0, or2 = 0.0;
    long long n = 0;
    bool finite_all = true;
    std::vector<float> refv((std::size_t) tokens * (std::size_t) out_stride);
    for (long long r = 0; r < b.rows_out; ++r)
        for (int p = 0; p < tokens; ++p) {
            const float got = fnx::da_row_token(b, t, r, p);
            const double want = fnx::da_row_token_f64(b, t, r, p);
            if (!std::isfinite(got)) finite_all = false;
            refv[(size_t) p * (size_t) out_stride + (size_t) r] = got;
            const double e = (double) got - want;
            se += e * e;
            ref2 += (double) got * got;
            orc2 += want * want;
            dot += (double) got * want;
            or2 += want * want;
            ++n;
        }
    check(finite_all, std::string(tag) + ": every row answers a number");
    const double rmse = n ? std::sqrt(se / (double) n) : 0.0;
    const double scale = std::sqrt(orc2 / (double) n) + 1e-300;
    const double rel = rmse / scale;
    const double cosv = (ref2 > 0.0 && or2 > 0.0) ? dot / (std::sqrt(ref2) * std::sqrt(or2)) : 0.0;
    check(rel < 1e-4,
          std::string(tag) + ": fp32 output within 1e-4 relative RMSE of the fp64 oracle (rel=" +
              std::to_string(rel) + ")");
    check(cosv > 0.99999, std::string(tag) + ": cosine with the fp64 oracle above 0.99999 (cos=" +
                              std::to_string(cosv) + ")");

    // determinism: the same figures, the same answer, bit for bit
    bool same = true;
    for (long long r = 0; r < b.rows_out && same; ++r)
        for (int p = 0; p < tokens; ++p)
            if (refv[(size_t) p * (size_t) out_stride + (size_t) r] != fnx::da_row_token(b, t, r, p)) same = false;
    check(same, std::string(tag) + ": asked twice, the same float every time");

    // and the same band reading an f16 row: the tier's activations are half precision, so this is the path a real
    // prompt pass walks
    b.x = hrow.data();
    b.x_f16 = 1;
    b.out = out.data();
    bool h_ok = true;
    for (long long r = 0; r < b.rows_out && h_ok; ++r)
        for (int p = 0; p < tokens; ++p) {
            const float got = fnx::da_row_token(b, t, r, p);
            if (!std::isfinite(got)) h_ok = false;
            // the half row holds the same values the float row did, so the answers have to agree exactly
            if (got != refv[(size_t) p * (size_t) out_stride + (size_t) r]) h_ok = false;
        }
    check(h_ok, std::string(tag) + ": an f16 row of the same values answers the same floats");
    (void) se;
}

// ------------------------------------------------------------------ 5a-dec. 17: the addition over a decode window
//
// Step 8b-5 let the difference ride a decode window too: src/l2_pf.hpp's dec_fold_apply(), called from
// src/l2_dec.cu's fold_window(). The arithmetic is not a second thing -- delta_apply.hpp:20-22 wrote that half off
// in advance ("the kernel takes x, basis, coef and out by pointer, so a later step can ... run it on a decode
// window"), and add_check above is what proves it. Three figures *are* different on that path, and this section is
// the regression for exactly those three:
//
//   1. the rows. A decode round answers a *compact* window: fill_round() hands gate|up's row, down's input row and
//      down's answer row the same number, `used + q` (l2_dec.cu:399-437), where a prompt pass numbers rows by token.
//      The addition therefore has to land this job's expert's difference on the answer row that compact number
//      names, reading the activation row it names. Proven by walking one window twice -- once through the box's own
//      job list, once through the record the kernel indexes -- and requiring the two answer arrays bit for bit.
//   2. the record layout. The box writes Job [w, n, y[MAXT], out[MAXT]]; the kernel indexes the prompt pass's BigJob
//      [w, n, y[PF_JOB], out[PF_JOB]]. Both put y[] at byte 8 and out[] at byte 72 of one and byte 264 of the other,
//      so a Job cast to a BigJob reads *another record's* answer rows: that is what l2_dec.cu's upload_fold_jobs()
//      is for, and the last two checks say so with offsets instead of with a comment. The engine build pins the two
//      real layouts (l2_dec.cu:38-42 static_assert on MAXT <= PF_JOB and on both offsets), so the copies below
//      cannot drift from src/kernels.hpp:19-38 without the tier refusing to compile.
//   3. the activation. A decode round's down GEMM builds h = silu(gate) * up in shared memory and drops it
//      (moe.cuh:611-617), so the fold supplies its own copy from the same swiglu_h16() the prompt pass uses: f16
//      rows over the card's FF slice, which is the shape this band's reader wants (add_check's f16 half proves the
//      reader and the f32 one agree).
//
// The last two are the rollback an operator reads on a live server: with the row not ok, or with every coefficient
// zero, the window's answer rows come back exactly as the base GEMM wrote them. That is what
// fold_reload_boundary() hands back at a quiet boundary (l2_pf.cu:3082), where every layer count goes to zero -- so
// "rolled back" and "adds nothing" are the same claim, and it is checkable here.
constexpr int DESK_PF_JOB = 64;    // kernels.hpp:28-32: the rows one big job can carry
constexpr int DESK_MAXT = 16;      // model.hpp:47: the rows one decode window can hold
struct DeskJob { int w; int n; int y[DESK_MAXT]; int out[DESK_MAXT]; };
struct DeskBigJob { int w; int n; int y[DESK_PF_JOB]; int out[DESK_PF_JOB]; };

static void dec_window_check(const Shape& sh, const char* tag) {
    for (int card = 0; card < (int) sh.cards.size(); ++card) {
        const std::string t = std::string(tag) + ":c" + std::to_string(card);
        DeltaBand b;
        std::string err;
        if (!dfold::band_dn(sh.geo, card, b, err)) {
            check(false, t + ": the decode window's band was refused: " + err);
            continue;
        }
        // The two figures dec_fold_apply() compares the caller's window against (l2_pf.cu's dec_fold_apply): the
        // band's columns and rows must be this window's down GEMM's own input and output widths, which for the tier
        // are this card's FF slice and the model's width. Said here so a band that means somebody else's rows is
        // caught before any of the arithmetic below is read as a pass.
        const long long slice = (long long) (sh.cards[card].ff1 - sh.cards[card].ff0);
        check(b.ncols == slice && b.rows_out == (long long) sh.cards[card].dn_n_out,
              t + ": this card's down band is its FF slice wide and the model's answer rows tall");

        // 21 compact rows over four experts: a rank-4 row, a rank-2 row carrying a whole MAXT of tokens of one
        // expert, a row nothing was agreed for, a row whose coefficients are all zero, and a second visit to the
        // rank-2 expert at other rows -- the kernel reads its table by the job's expert, not by the job's index.
        const int NW = 5, NROWS = 21;
        DeskJob box[NW];
        for (int i = 0; i < NW; ++i) {
            box[i].w = 0;
            box[i].n = 0;
            for (int q = 0; q < DESK_MAXT; ++q) { box[i].y[q] = -1; box[i].out[q] = -1; }
        }
        box[0].w = 0; box[0].n = 1;
        box[0].y[0] = 0; box[0].out[0] = 0;
        box[1].w = 1; box[1].n = DESK_MAXT;
        for (int q = 0; q < DESK_MAXT; ++q) { box[1].y[q] = 1 + q; box[1].out[q] = 1 + q; }
        box[2].w = 2; box[2].n = 1;
        box[2].y[0] = 17; box[2].out[0] = 17;
        box[3].w = 3; box[3].n = 1;
        box[3].y[0] = 18; box[3].out[0] = 18;
        box[4].w = 1; box[4].n = 2;
        box[4].y[0] = 19; box[4].y[1] = 20;
        box[4].out[0] = 19; box[4].out[1] = 20;

        // The widening itself, the way l2_dec.cu:upload_fold_jobs() does it: what is already there, copied, and
        // nothing read past n.
        DeskBigJob big[NW];
        for (int i = 0; i < NW; ++i) {
            big[i].w = box[i].w;
            big[i].n = box[i].n;
            for (int q = 0; q < DESK_PF_JOB; ++q) { big[i].y[q] = -2; big[i].out[q] = -2; }
            for (int q = 0; q < box[i].n; ++q) { big[i].y[q] = box[i].y[q]; big[i].out[q] = box[i].out[q]; }
        }
        bool widened = true;
        for (int i = 0; i < NW && widened; ++i)
            for (int q = 0; q < box[i].n; ++q)
                if (big[i].w != box[i].w || big[i].y[q] != box[i].y[q] || big[i].out[q] != box[i].out[q]) widened = false;
        check(widened, t + ": widening a window's rows keeps every expert, activation row and answer row");

        // The tables, one per expert the window names. Expert 2 has nothing agreed (ok = 0) and expert 3 has a rank
        // of numbers that are all zero: both are the shape a rolled-back ledger leaves behind.
        const std::size_t chans = sh.geo.chans;
        std::vector<std::vector<float>> basis(4);
        DeltaTab tabs[4];
        unsigned long long x = 0x9E3779B97F4A7C15ull;
        auto rnd = [&]() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            return (float) (((double) (x >> 11) / 9007199254740992.0) * 2.0 - 1.0);
        };
        for (int e = 0; e < 4; ++e) {
            tabs[e] = DeltaTab{};
            // The ranks are 4 / 2 / 1 / 1 rather than four wide ones because a basis is a row of the model's whole
            // wide row, and on the wide shape a desk that asks for 14 of them asks for 275 MB of them.
            const int rank = (e == 0) ? 4 : (e == 1 ? 2 : 1);
            basis[e].assign((std::size_t) rank * chans, 0.f);
            for (std::size_t i = 0; i < basis[e].size(); ++i) basis[e][i] = rnd() * 0.01f;
            tabs[e].basis = basis[e].data();
            tabs[e].chans = (long long) chans;
            tabs[e].rank = rank;
            tabs[e].ok = (e == 2) ? 0 : 1;
            if (e != 3)
                for (int j = 0; j < rank; ++j) tabs[e].coef[j] = rnd() * 0.2f;
        }

        // The activation: f16 rows of this card's FF slice, one per answer row of the window.
        std::vector<unsigned short> hv((std::size_t) NROWS * (std::size_t) b.ncols);
        for (std::size_t i = 0; i < hv.size(); ++i)
            hv[i] = h16_of((int) ((i * 41u + 7u) % 33u) - 16);
        b.x = hv.data();
        b.x_f16 = 1;
        b.x_stride = b.ncols;
        b.x_col0 = 0;

        // The rows the down GEMM answered, before anybody adds anything. Not zero, so "untouched" below is a fact
        // about the addition and not an artefact of an empty array.
        const long long out_stride = b.rows_out;
        std::vector<float> base((std::size_t) NROWS * (std::size_t) out_stride);
        for (std::size_t i = 0; i < base.size(); ++i)
            base[i] = (float) ((int) ((i * 13u + 5u) % 29u) - 14) / 8.0f;

        // Walk A: the box's own list, in the order the round filled it. Walk B: the record the kernel indexes. The
        // two have to be the same array when they finish, or the fold is learning one window and answering another.
        std::vector<float> want = base, got = base;
        bool guarded = true;
        for (int i = 0; i < NW; ++i) {
            const DeltaTab& tb = tabs[box[i].w];
            const DeltaTab& tg = tabs[big[i].w];
            if (!tb.ok || !tb.basis) {
                if (!tg.ok || !tg.basis) continue;
                guarded = false;
            }
            for (int q = 0; q < box[i].n; ++q)
                for (long long r = 0; r < out_stride; ++r)
                    want[(size_t) box[i].out[q] * (size_t) out_stride + (size_t) r] +=
                        fnx::da_row_token(b, tb, r, box[i].y[q]);
        }
        for (int i = 0; i < NW; ++i) {
            const DeltaTab& tg = tabs[big[i].w];
            if (!tg.ok || !tg.basis) continue;   // k_delta_apply's own guard (:54), kept literally
            for (int q = 0; q < big[i].n; ++q)
                for (long long r = 0; r < out_stride; ++r)
                    got[(size_t) big[i].out[q] * (size_t) out_stride + (size_t) r] +=
                        fnx::da_row_token(b, tg, r, big[i].y[q]);
        }
        check(guarded, t + ": both walks refuse the same rows the kernel refuses");
        check(got == want,
              t + ": a compact decode window adds the same floats through the kernel's record and the box's own");

        // The rows that must not move: expert 2 (nothing agreed) and expert 3 (a rank of zeros). This is the
        // rollback's whole contract, and it is why dec_fired can be 0 on a window whose band is perfectly good.
        bool still_base = true;
        for (int q = 0; q < 2; ++q) {
            const int row = (q == 0) ? box[2].out[0] : box[3].out[0];
            for (long long r = 0; r < out_stride; ++r)
                if (got[(size_t) row * (size_t) out_stride + (size_t) r] != base[(size_t) row * (size_t) out_stride + (size_t) r])
                    still_base = false;
        }
        check(still_base, t + ": a row nothing was agreed for, and a row of zero coefficients, keep the mother's answer");

        // And the rows that must move: a rank-4 difference over a whole FF slice does not leave an answer row alone.
        long long moved = 0;
        for (long long r = 0; r < out_stride; ++r)
            if (got[(size_t) box[0].out[0] * (size_t) out_stride + (size_t) r] !=
                base[(size_t) box[0].out[0] * (size_t) out_stride + (size_t) r])
                ++moved;
        check(moved > out_stride * 9 / 10,
              t + ": a rank-4 row moves nearly every answer row it covers (" + std::to_string(moved) + " of " +
                  std::to_string(out_stride) + ")");

        // The trap the widening exists for: out[] is at byte 72 of a Job and byte 264 of a BigJob, so reading the
        // box's record where the kernel reads its own lands on a *different record's* bytes.
        const long long job_out_at = (long long) ((const char*) &box[0].out[0] - (const char*) &box[0]);
        const long long big_out_at = (long long) ((const char*) &big[0].out[0] - (const char*) &big[0]);
        check(job_out_at == 8 + 4 * (long long) DESK_MAXT && big_out_at == 8 + 4 * (long long) DESK_PF_JOB &&
                  job_out_at != big_out_at,
              t + ": the two job records put out[] at byte " + std::to_string(job_out_at) + " and byte " +
                  std::to_string(big_out_at));
        int misread = 0;
        std::memcpy(&misread, (const char*) &box[0] + big_out_at, sizeof(int));
        check(misread != box[0].out[0],
              t + ": a Job read as a BigJob would answer row " + std::to_string(misread) + " instead of row " +
                  std::to_string(box[0].out[0]));
    }
}

// ------------------------------------------------------------------ 5b. the masked half, added onto the answer
//
// An ACTIVE_CHAN_DELTA names channels where a LOWRANK_DELTA names vectors, so what has to be proven is a different
// thing: not "the rank terms sum to the basis", but "every channel the bank's mask names lands at the answer of the
// row that reads it, exactly once, and nowhere else".  Three independent readings of the same figure:
//   * da_chan_span's two binary searches over the bank's ascending channel list,
//   * a walk of that list which assigns each channel to a band row by arithmetic (a re-proof of da_wide, the same
//     mapping cover() walks channel by channel), and
//   * delta_decode.hpp:98 active_chan_compose_row -- Step 2b's seat path, which writes the masked floats back into a
//     whole row -- dotted with the activation in fp64.  Method C never builds that row, so if the two agree to the
//     bit then one model does not score a folded row differently from a seated one.
static void chan_add_check(const Shape& sh, int which, int card, std::size_t step, const char* tag) {
    DeltaBand b;
    std::string err;
    const bool ok = which ? dfold::band_dn(sh.geo, card, b, err) : dfold::band_gu(sh.geo, card, b, err);
    if (!ok) {
        check(false, std::string(tag) + ": chan band refused: " + err);
        return;
    }
    const std::size_t chans = sh.geo.chans;
    // The bank's mask: one channel in `step`, plus the edges a seat gets wrong -- the first channel of the row, the
    // last one, and 1,642,592, the channel run/20261221-182537 saw a plane leave with no value it could seat.
    std::vector<unsigned char> mask((chans + 7u) / 8u, 0);
    for (std::size_t c = 0; c < chans; c += step) ddec::chan_put(mask.data(), c);
    ddec::chan_put(mask.data(), chans - 1);
    if (chans > 1642592u) ddec::chan_put(mask.data(), 1642592u);

    std::string aerr;
    const std::string src = std::string("chan-add-") + tag + "-" + std::to_string(step);
    const int ci = dfold::add_chan_mask(mask.data(), mask.size(), (long long) chans, src, aerr);
    const dfold::Chan* cm = (ci >= 0) ? dfold::chan_at(ci) : nullptr;
    check(cm != nullptr, std::string(tag) + ": a bank's channel mask registers: " + aerr);
    if (!cm) return;
    check(cm->w.size() == ddec::chan_count(mask.data(), chans),
          std::string(tag) + ": the list is exactly the channels the mask names (" +
              std::to_string(cm->w.size()) + " of " + std::to_string(chans) + ")");
    bool ascending = true, inside = true;
    for (std::size_t k = 0; k < cm->w.size(); ++k) {
        if (k && cm->w[k] <= cm->w[k - 1]) ascending = false;
        if ((std::size_t) cm->w[k] >= chans) inside = false;
    }
    check(ascending && inside, std::string(tag) + ": the list is ascending and stays inside the row it was cut over");

    std::vector<float> vals(cm->w.size());
    for (std::size_t k = 0; k < vals.size(); ++k)
        vals[k] = (float) (((double) ((k * 1000003u) % 2001u) - 1000.0) / 4.0e5);

    DeltaChanTab t;
    t.w = cm->w.data();
    t.vals = vals.data();
    t.n = (long long) cm->w.size();
    t.ok = 1;

    // ---- 1. which entries belong to this row: the two searches against arithmetic, for every row of this band
    std::vector<long long> want((std::size_t) b.rows_out, 0);
    for (std::size_t k = 0; k < cm->w.size(); ++k) {
        const long long c = (long long) cm->w[k];
        long long r = -1, col = -1;
        if (c >= b.low_base && c < b.low_base + b.split_at * b.row_stride_vals) {
            r = (c - b.low_base) / b.row_stride_vals;
            col = (c - b.low_base) % b.row_stride_vals;
        } else if (c >= b.up_base && c < b.up_base + (b.rows_out - b.split_at) * b.row_stride_vals) {
            r = b.split_at + (c - b.up_base) / b.row_stride_vals;
            col = (c - b.up_base) % b.row_stride_vals;
        }
        if (r >= 0 && r < b.rows_out && col < b.ncols) want[(std::size_t) r]++;
    }
    bool span_ok = true;
    long long touched = 0;
    for (long long r = 0; r < b.rows_out; ++r) {
        long long k0 = 0, k1 = 0, rb = 0;
        fnx::da_chan_span(t, b, r, k0, k1, rb);
        if (k1 - k0 != want[(std::size_t) r]) span_ok = false;
        touched += k1 - k0;
    }
    check(span_ok, std::string(tag) + ": every row takes exactly the entries that read it (" + std::to_string(touched) +
                        " of " + std::to_string(cm->w.size()) + ")");
    check(touched > 0, std::string(tag) + ": this band does read at least one masked channel");

    // ---- 2. the activation, the answer, and the three readings
    const int tokens = 3;
    std::vector<float> xrow((std::size_t) tokens * (std::size_t) b.ncols);
    std::vector<unsigned short> hrow((std::size_t) tokens * (std::size_t) b.ncols);
    for (std::size_t i = 0; i < xrow.size(); ++i) {
        const int k = (int) ((i * 41u + 7u) % 31u) - 15;   // exact in f16 (k/16), and every row different
        xrow[i] = (float) k / 16.0f;
        hrow[i] = h16_of(k);
    }
    const long long out_stride = b.rows_out;
    std::vector<float> out((std::size_t) tokens * (std::size_t) out_stride, 0.f);
    b.x = xrow.data();
    b.x_f16 = 0;
    b.x_stride = b.ncols;
    b.x_col0 = 0;
    b.out = out.data();
    b.out_stride = out_stride;

    // a difference of nothing: the base's answer stays exactly what it was, bit for bit
    DeltaChanTab z = t;
    std::vector<float> zeros(vals.size(), 0.f);
    z.vals = zeros.data();
    bool zero_exact = true;
    for (long long r = 0; r < b.rows_out; ++r)
        for (int p = 0; p < tokens; ++p)
            if (fnx::da_chan_row_token(z, b, r, p) != 0.0f) zero_exact = false;
    check(zero_exact, std::string(tag) + ": a masked difference of nothing writes nothing at all");

    // Step 2b's row-at-a-time compose, dotted with the same activation in fp64.  Both readings walk the same
    // channels in the same ascending order, so "close" is not the standard here: the answer has to be the same double.
    std::vector<float> composed(chans, 0.f);
    ddec::active_chan_compose_row(vals.data(), mask.data(), chans, composed.data());
    bool bit_exact = true;
    double se = 0.0, ref2 = 0.0, orc2 = 0.0, dot = 0.0;
    long long n = 0;
    std::vector<float> refv((std::size_t) tokens * (std::size_t) out_stride);
    for (long long r = 0; r < b.rows_out; ++r) {
        long long k0 = 0, k1 = 0, rb = 0;
        fnx::da_chan_span(t, b, r, k0, k1, rb);
        for (int p = 0; p < tokens; ++p) {
            double seated = 0.0;
            for (long long c = 0; c < b.ncols; ++c)
                seated += (double) composed[rb + c] *
                          (double) xrow[(std::size_t) p * (std::size_t) b.ncols + (std::size_t) c];
            const double want64 = seated;
            const double got64 = fnx::da_chan_row_token_f64(t, b, r, p);
            if (got64 != want64) bit_exact = false;
            const float got = fnx::da_chan_row_token(t, b, r, p);
            refv[(std::size_t) p * (std::size_t) out_stride + (std::size_t) r] = got;
            const double e = (double) got - want64;
            se += e * e;
            ref2 += (double) got * (double) got;
            orc2 += want64 * want64;
            dot += (double) got * want64;
            ++n;
        }
    }
    check(bit_exact, std::string(tag) + ": added at the output, the same fp64 answer as composing the whole row");
    const double rmse = n ? std::sqrt(se / (double) n) : 0.0;
    const double scale = std::sqrt(orc2 / (double) n) + 1e-300;
    const double cosv = (ref2 > 0.0 && orc2 > 0.0) ? dot / (std::sqrt(ref2) * std::sqrt(orc2)) : 0.0;
    check(rmse / scale < 1e-4,
          std::string(tag) + ": the fp32 lane sum is within 1e-4 relative RMSE of it (rel=" + std::to_string(rmse / scale) + ")");
    check(cosv > 0.99999, std::string(tag) + ": cosine with it above 0.99999 (cos=" + std::to_string(cosv) + ")");

    bool same = true;
    for (long long r = 0; r < b.rows_out && same; ++r)
        for (int p = 0; p < tokens; ++p)
            if (refv[(std::size_t) p * (std::size_t) out_stride + (std::size_t) r] != fnx::da_chan_row_token(t, b, r, p))
                same = false;
    check(same, std::string(tag) + ": asked twice, the same float every time");

    b.x = hrow.data();
    b.x_f16 = 1;
    bool h_ok = true;
    for (long long r = 0; r < b.rows_out && h_ok; ++r)
        for (int p = 0; p < tokens; ++p)
            if (refv[(std::size_t) p * (std::size_t) out_stride + (std::size_t) r] != fnx::da_chan_row_token(t, b, r, p))
                h_ok = false;
    check(h_ok, std::string(tag) + ": an f16 row of the same values answers the same floats");

    // ---- 3. a masked channel of another row's window adds nothing here.  Keep only the floats this row reads: the
    // answer has to be unchanged, and with none of them kept it has to be exactly zero.  That is the proof that no
    // window reaches into a neighbour row's channels -- the one thing a bit list makes easy to get wrong.
    bool window_exact = true;
    std::vector<float> only(vals.size(), 0.f);
    for (long long r = 0; r < b.rows_out && window_exact; ++r) {
        long long k0 = 0, k1 = 0, rb = 0;
        fnx::da_chan_span(t, b, r, k0, k1, rb);
        DeltaChanTab one = t;
        for (std::size_t k = 0; k < only.size(); ++k)
            only[k] = (k >= (std::size_t) k0 && k < (std::size_t) k1) ? vals[k] : 0.f;
        one.vals = only.data();
        for (int p = 0; p < tokens; ++p)
            if (fnx::da_chan_row_token(one, b, r, p) != refv[(std::size_t) p * (std::size_t) out_stride + (std::size_t) r])
                window_exact = false;
        DeltaChanTab none = t;
        none.vals = zeros.data();
        for (int p = 0; p < tokens; ++p)
            if (fnx::da_chan_row_token(none, b, r, p) != 0.0f) window_exact = false;
    }
    check(window_exact, std::string(tag) + ": a row adds its own masked channels and no other row's");
}

// ------------------------------------------------------------------ 5c. the plane, added onto the answer
//
// A BITPLANE_SLICE names neither vectors nor floats: it is one bit per channel of an integer split, and the only
// arithmetic it knows is the unit its index carries (src/bank128.hpp's delta record, which bank128.hpp:892's check
// has already tied to the plane the record names).  Method C adds that unit onto the answer the band's GEMM wrote,
// once per set bit this band's slice names, and three things are then provable -- the same three the masked half
// proves, in the shape a bit list can get them wrong in:
//   * a set bit lands at the answer of its own row and nowhere else.  A bit list makes a neighbour row's channel one
//     index away, which is precisely how the seat path left channel 1,642,592 with no value it could hold
//     (run/20261221-182537), so channel 1,642,592 is set in every fixture below;
//   * the figure is the one delta_decode.hpp:520 would have multiplied had it composed the whole row first.  The
//     oracle spells the row exactly the way that line does -- unit where the bit is set, nothing where it is not --
//     and is dotted with the activation in fp64, so "close" is not the standard: one model must not score a folded
//     row differently from a seated one;
//   * the width the bits were cut over is the row's own.  A slice cut over a narrower row than the band reads has
//     bytes that belong to no channel of this row, and those bytes must add nothing rather than somebody's left over
//     bit.
static void plane_add_check(const Shape& sh, int which, int card, std::size_t step, float unit, const char* tag) {
    DeltaBand b;
    std::string err;
    const bool ok = which ? dfold::band_dn(sh.geo, card, b, err) : dfold::band_gu(sh.geo, card, b, err);
    if (!ok) {
        check(false, std::string(tag) + ": plane band refused: " + err);
        return;
    }
    const std::size_t chans = sh.geo.chans;
    std::vector<unsigned char> bits(ddec::delta_round8((chans + 7u) / 8u), 0);
    for (std::size_t c = 0; c < chans; c += step) ddec::chan_put(bits.data(), c);
    ddec::chan_put(bits.data(), chans - 1);
    if (chans > 1642592u) ddec::chan_put(bits.data(), 1642592u);

    DeltaPlaneTab t;
    t.bits = bits.data();
    t.unit = unit;
    t.chans = (long long) chans;
    t.ok = 1;
    check(ddec::delta_row_bytes(fnx::bank128::TagBitplaneSlice, 0, chans, 0) == bits.size(),
          std::string(tag) + ": a plane's payload is one bit per channel of this row, rounded to the bank's align (" +
              std::to_string(bits.size()) + " bytes over " + std::to_string(chans) + " channels)");

    // ---- 1. a plane with no bits set writes nothing at all, which is the one case a seat used to fake by writing 0
    std::vector<unsigned char> nobits(bits.size(), 0);
    DeltaPlaneTab z = t;
    z.bits = nobits.data();

    // ---- 2. the activation, the answer, and the two readings
    const int tokens = 3;
    std::vector<float> xrow((std::size_t) tokens * (std::size_t) b.ncols);
    std::vector<unsigned short> hrow(xrow.size());
    for (std::size_t i = 0; i < xrow.size(); ++i) {
        const int k = (int) ((i * 41u + 7u) % 31u) - 15;   // exact in f16 (k/16), and every row different
        xrow[i] = (float) k / 16.0f;
        hrow[i] = h16_of(k);
    }
    const long long out_stride = b.rows_out;
    std::vector<float> out((std::size_t) tokens * (std::size_t) out_stride, 0.f);
    b.x = xrow.data();
    b.x_f16 = 0;
    b.x_stride = b.ncols;
    b.x_col0 = 0;
    b.out = out.data();
    b.out_stride = out_stride;

    bool zero_exact = true;
    for (long long r = 0; r < b.rows_out; ++r)
        for (int p = 0; p < tokens; ++p)
            if (fnx::da_plane_row_token(z, b, r, p) != 0.0f) zero_exact = false;
    check(zero_exact, std::string(tag) + ": a plane with no bit set writes nothing at all");

    // The row the seat path would have built, spelled the way delta_decode.hpp spells it, then dotted in fp64.
    std::vector<float> composed(chans, 0.f);
    for (std::size_t c = 0; c < chans; ++c) composed[c] = ddec::chan_get(bits.data(), c) ? unit : 0.0f;
    bool bit_exact = true;
    double se = 0.0, ref2 = 0.0, orc2 = 0.0, dot = 0.0;
    long long n = 0;
    std::vector<float> refv((std::size_t) tokens * (std::size_t) out_stride);
    for (long long r = 0; r < b.rows_out; ++r) {
        const long long row_base = fnx::da_wide(b, r, 0);
        for (int p = 0; p < tokens; ++p) {
            double seated = 0.0;
            for (long long c = 0; c < b.ncols; ++c) {
                const long long chan = row_base + c;
                if (chan >= (long long) chans) break;
                seated += (double) composed[(std::size_t) chan] *
                          (double) xrow[(std::size_t) p * (std::size_t) b.ncols + (std::size_t) c];
            }
            const double want64 = seated;
            const double got64 = fnx::da_plane_row_token_f64(t, b, r, p);
            if (got64 != want64) bit_exact = false;
            const float got = fnx::da_plane_row_token(t, b, r, p);
            refv[(std::size_t) p * (std::size_t) out_stride + (std::size_t) r] = got;
            const double e = (double) got - want64;
            se += e * e;
            ref2 += (double) got * (double) got;
            orc2 += want64 * want64;
            dot += (double) got * want64;
            ++n;
        }
    }
    check(bit_exact, std::string(tag) + ": added at the output, the same fp64 answer as composing the whole row");
    const double rmse = n ? std::sqrt(se / (double) n) : 0.0;
    const double scale = std::sqrt(orc2 / (double) n) + 1e-300;
    const double cosv = (ref2 > 0.0 && orc2 > 0.0) ? dot / (std::sqrt(ref2) * std::sqrt(orc2)) : 0.0;
    check(rmse / scale < 1e-4, std::string(tag) + ": the fp32 lane sum is within 1e-4 relative RMSE of it (rel=" +
                                    std::to_string(rmse / scale) + ")");
    check(cosv > 0.99999, std::string(tag) + ": cosine with it above 0.99999 (cos=" + std::to_string(cosv) + ")");

    bool same = true;
    for (long long r = 0; r < b.rows_out && same; ++r)
        for (int p = 0; p < tokens; ++p)
            if (refv[(std::size_t) p * (std::size_t) out_stride + (std::size_t) r] !=
                fnx::da_plane_row_token(t, b, r, p))
                same = false;
    check(same, std::string(tag) + ": asked twice, the same float every time");

    b.x = hrow.data();
    b.x_f16 = 1;
    bool h_ok = true;
    for (long long r = 0; r < b.rows_out && h_ok; ++r)
        for (int p = 0; p < tokens; ++p)
            if (refv[(std::size_t) p * (std::size_t) out_stride + (std::size_t) r] !=
                fnx::da_plane_row_token(t, b, r, p))
                h_ok = false;
    check(h_ok, std::string(tag) + ": an f16 row of the same values answers the same floats");
    b.x = xrow.data();
    b.x_f16 = 0;

    // ---- 3. a row adds its own slice and no other row's.  Keep only the bits inside this row's own window of the
    // row: the answer has to be unchanged; keep only the bits outside it and the answer has to be exactly zero.
    // A wide band is 4.9M channels over a thousand rows, so the two probes below walk a stride of rows rather than
    // every one: the first row, the row that carries channel 1,642,592, the last row, and a stride between them.
    bool window_exact = true;
    long long window_probe = 1;
    while (window_probe * 256ll < b.rows_out) window_probe *= 2;
    std::vector<long long> probes;
    for (long long r = 0; r < b.rows_out; r += window_probe) probes.push_back(r);
    probes.push_back(b.rows_out - 1);
    for (long long r : probes) {
        const long long row_base = fnx::da_wide(b, r, 0);
        std::vector<unsigned char> mine(bits.size(), 0), theirs(bits.size(), 0);
        for (long long c = row_base - (row_base % window_probe); c < row_base; c += window_probe) {
            if (c >= 0 && c < (long long) chans && ddec::chan_get(bits.data(), (std::size_t) c))
                ddec::chan_put(theirs.data(), (std::size_t) c);
        }
        for (long long c = row_base; c < row_base + b.ncols && c < (long long) chans; ++c)
            if (ddec::chan_get(bits.data(), (std::size_t) c)) ddec::chan_put(mine.data(), (std::size_t) c);
        for (long long c = row_base + b.ncols; c < (long long) chans; c += window_probe)
            if (ddec::chan_get(bits.data(), (std::size_t) c)) ddec::chan_put(theirs.data(), (std::size_t) c);
        DeltaPlaneTab mine_t = t, theirs_t = t;
        mine_t.bits = mine.data();
        theirs_t.bits = theirs.data();
        for (int p = 0; p < tokens; ++p) {
            if (fnx::da_plane_row_token(mine_t, b, r, p) !=
                refv[(std::size_t) p * (std::size_t) out_stride + (std::size_t) r])
                window_exact = false;
            if (fnx::da_plane_row_token(theirs_t, b, r, p) != 0.0f) window_exact = false;
        }
    }
    check(window_exact, std::string(tag) + ": a row adds its own slice's bits and no other row's");

    // ---- 4. the row's own width, and not the band's column count.  Narrow the row to the channels below this row's
    // first and the row answers exactly zero while every other row keeps its answer byte for byte.
    bool width_exact = true;
    for (long long r : probes) {
        const long long row_base = fnx::da_wide(b, r, 0);
        DeltaPlaneTab cut = t;
        cut.chans = row_base;
        for (int p = 0; p < tokens; ++p) {
            if (fnx::da_plane_row_token(cut, b, r, p) != 0.0f) width_exact = false;
            for (long long other : probes) {
                if (other >= r) continue;
                if (fnx::da_plane_row_token(cut, b, other, p) !=
                    refv[(std::size_t) p * (std::size_t) out_stride + (std::size_t) other])
                    width_exact = false;
            }
        }
    }
    check(width_exact, std::string(tag) + ": a slice cut for a narrower row adds nothing to channels it never had");
}

// The mask's byte width, its padding bits and its deduplication -- the three ways a bit list is refused.
static void chan_pad_check() {
    const long long narrow = 100;   // 100 channels: 13 bytes of mask rounded up to 16, so bits 100..127 are padding
    std::string err;
    std::vector<unsigned char> m(ddec::delta_round8(((std::size_t) narrow + 7u) / 8u), 0);
    for (long long c = 0; c < narrow; ++c) ddec::chan_put(m.data(), (std::size_t) c);
    const int a = dfold::add_chan_mask(m.data(), m.size(), narrow, "chan-pad", err);
    const dfold::Chan* ca = (a >= 0) ? dfold::chan_at(a) : nullptr;
    check(ca != nullptr && ca->w.size() == (std::size_t) narrow, "a narrow mask registers its whole row: " + err);

    // a stray bit past the width is padding, exactly as delta_decode.hpp:436 chan_count ignores it
    ddec::chan_put(m.data(), (std::size_t) narrow + 3);
    const int again2 = dfold::add_chan_mask(m.data(), m.size(), narrow, "chan-pad-stray", err);
    const dfold::Chan* cb = (again2 >= 0) ? dfold::chan_at(again2) : nullptr;
    check(cb != nullptr && ca && cb->w == ca->w, "a padding bit past the row's width names no channel");

    // the same bank asked twice is one list, not two (a row noted again must not cost the tier another copy)
    const int again = dfold::add_chan_mask(m.data(), m.size(), narrow, "chan-pad", err);
    check(again == a && a >= 0, "the same bank's mask asked for twice is the same list");

    m.assign(ddec::delta_round8(((std::size_t) narrow + 7u) / 8u) + 8u, 0);
    for (long long c = 0; c < narrow; ++c) ddec::chan_put(m.data(), (std::size_t) c);
    check(dfold::add_chan_mask(m.data(), m.size(), narrow, "chan-pad-wide", err) < 0 &&
              err.find("bytes of channel mask were offered for") != std::string::npos,
          "a mask cut for another width is refused with both figures: " + err);
    check(dfold::add_chan_mask(m.data(), 0, narrow, "chan-pad-empty", err) < 0, "no mask at all is refused");
    const std::vector<unsigned char> none(16, 0);
    check(dfold::add_chan_mask(none.data(), none.size(), 120, "chan-pad-none", err) < 0 &&
              err.find("masks no channel") != std::string::npos,
          "a mask that names nothing is refused, not folded into a difference of nothing: " + err);
}

// 5c. the row that owns masked floats: what is refused, and what a refusal leaves behind.
//
// The pairing between a bank's list and a row's floats is the whole safety of this tag -- a row carrying one float
// more or less than the mask names is a bank cut against another mask, and the tier would add channel A's value to
// channel B's activation forever.  So every mismatch is refused before a byte of the ledger is touched, and the row
// that was there before keeps standing (the same promise note_row() makes).
static void chan_refuse_check() {
    constexpr int kNL = 48, kNEXP = 512;
    dfold::ensure_rows(kNL, kNEXP);
    const long long narrow = 256;
    std::string err;
    std::vector<unsigned char> m(ddec::delta_round8(((std::size_t) narrow + 7u) / 8u), 0);
    for (long long c = 0; c < narrow; c += 32) ddec::chan_put(m.data(), (std::size_t) c);
    const int ci = dfold::add_chan_mask(m.data(), m.size(), narrow, "chan-refuse", err);
    const dfold::Chan* cm = (ci >= 0) ? dfold::chan_at(ci) : nullptr;
    check(cm != nullptr && cm->w.size() == 8, "the refusal fixture: eight masked channels: " + err);
    if (!cm) return;
    std::vector<float> v(cm->w.size(), 2.5e-4f);
    std::string nerr;
    const int row = 24560;
    const bool wrote = dfold::note_chan_row(row, narrow, 8, ci, v.data(), v.size(), "5a43dd85f6b147f4", 500, 4096ull,
                                            0x5a43dd85f6b147f4ull, 9ull, nerr);
    dfold::Entry good;
    (void) dfold::get_row(row, good);
    check(wrote && good.usable && good.kind == 1 && good.chan == ci && good.n_active == 8 && good.rank == 0 &&
              good.basis < 0 && good.chans == narrow && good.gen == 9ull &&
              std::string(good.digest) == "5a43dd85f6b147f4",
          "a masked row is noted with its own kind, its bank's list and its digest: " + nerr);

    std::vector<float> shortv(v.size() - 1, 1e-4f);
    std::vector<float> nanv = v;
    nanv[3] = std::numeric_limits<float>::quiet_NaN();
    // finite floats, but summed they reach past what a float can take added onto a weight (delta_fold.hpp:700)
    std::vector<float> hugev(v.size(), 5.0e29f);
    bool refused = true;
    if (dfold::note_chan_row(row, narrow, 8, ci, shortv.data(), shortv.size(), "5a43dd85f6b147f4", 500, 4096ull, 1ull,
                             9ull, nerr) || nerr.find("channels and this row carries") == std::string::npos) {
        refused = false;
        std::printf("  float count refusal: %s\n", nerr.c_str());
    }
    if (dfold::note_chan_row(row, narrow, 8, -1, v.data(), v.size(), "5a43dd85f6b147f4", 500, 4096ull, 1ull, 9ull,
                             nerr) || nerr.find("was never registered") == std::string::npos) {
        refused = false;
        std::printf("  unregistered list: %s\n", nerr.c_str());
    }
    if (dfold::note_chan_row(row, 200, 8, ci, v.data(), v.size(), "5a43dd85f6b147f4", 500, 4096ull, 1ull, 9ull, nerr) ||
        nerr.find("points at mask") == std::string::npos) {
        refused = false;
        std::printf("  narrower row: %s\n", nerr.c_str());
    }
    if (dfold::note_chan_row(row, narrow, 8, ci, nanv.data(), nanv.size(), "5a43dd85f6b147f4", 500, 4096ull, 1ull,
                             9ull, nerr) || nerr.find("is not a number") == std::string::npos) {
        refused = false;
        std::printf("  not-a-number: %s\n", nerr.c_str());
    }
    if (dfold::note_chan_row(row, narrow, 8, ci, hugev.data(), hugev.size(), "5a43dd85f6b147f4", 500, 4096ull, 1ull,
                             9ull, nerr) || nerr.find("which a float cannot") == std::string::npos) {
        refused = false;
        std::printf("  unreachable: %s\n", nerr.c_str());
    }
    if (dfold::note_chan_row(row, narrow, 8, ci, v.data(), v.size(), "5a43dd85f6b147f45a43dd85", 500, 4096ull, 1ull,
                             9ull, nerr) || nerr.find("16 hex characters") == std::string::npos) {
        refused = false;
        std::printf("  wrong digest: %s\n", nerr.c_str());
    }
    if (dfold::note_chan_row(row, narrow, 8, ci, v.data(), v.size(), "5a43dd85f6b147f4", -1, 4096ull, 1ull, 9ull,
                             nerr) || nerr.find("a base nobody can name") == std::string::npos) {
        refused = false;
        std::printf("  unnamed base: %s\n", nerr.c_str());
    }
    dfold::Entry after;
    check(refused, "every mismatch a masked row can carry is refused with the words for it");
    check(dfold::get_row(row, after) && after.usable && after.n_active == 8 && after.gen == 9ull,
          "and a refusal leaves the row noted before it standing, not half-written");

    // out of the table: the same two figures the low-rank path answers with, so an asset aimed at another model says
    // which row it tried to write and how big the ledger is
    std::string over_err;
    check(!dfold::note_chan_row(kNL * kNEXP, narrow, 8, ci, v.data(), v.size(), "5a43dd85f6b147f4", 500, 4096ull,
                                1ull, 9ull, over_err) &&
              over_err.find("outside a ledger") != std::string::npos,
          "a masked row outside the ledger is refused with both figures: " + over_err);
    check(!dfold::note_chan_row(row, narrow, 8, ci, nullptr, v.size(), "5a43dd85f6b147f4", 500, 4096ull, 1ull, 9ull,
                                over_err),
          "and a row with no floats at all is refused rather than added as nothing: " + over_err);
}

// The way a plane is refused: a bit list cut for another width, a plane outside the 32 an integer has, a unit that
// adds nothing or is not a number, a reach a float cannot hold, and the same base naming the other two tags have to
// answer to.  Every one of these leaves the row noted before it standing -- a refusal that half-writes is how a
// silent wrong weight gets a seat.
static void plane_refuse_check() {
    constexpr int kNL = 48, kNEXP = 512;
    dfold::ensure_rows(kNL, kNEXP);
    const long long narrow = 256;
    const std::size_t nb = ddec::delta_round8(((std::size_t) narrow + 7u) / 8u);
    std::vector<unsigned char> bits(nb, 0);
    for (long long c = 0; c < narrow; c += 32) ddec::chan_put(bits.data(), (std::size_t) c);

    std::string nerr;
    const int row = 24561;
    const bool wrote = dfold::note_plane_row(row, narrow, 8, bits.data(), nb, 4, 0.0625f, "5a43dd85f6b147f4", 500,
                                             4096ull, 0x5a43dd85f6b147f4ull, 11ull, nerr);
    dfold::Entry good;
    (void) dfold::get_row(row, good);
    check(wrote && good.usable && good.kind == 2 && good.plane_index == 4 && good.unit == 0.0625f &&
              good.bits.size() == nb && good.chan < 0 && good.basis < 0 && good.n_active == 0 &&
              good.chans == narrow && good.gen == 11ull && std::string(good.digest) == "5a43dd85f6b147f4",
          "a plane row is noted with its own kind, its bits, its unit and its digest: " + nerr);

    const unsigned long long payload =
        ddec::delta_row_bytes(fnx::bank128::TagBitplaneSlice, 0, (std::size_t) narrow, 0);
    check(dfold::entry_payload_bytes(good) == payload && payload == nb && payload < good.row_bytes,
          "and what it carries in place of the row is the bit list itself: " + std::to_string(payload) +
              " bytes against a " + std::to_string(good.row_bytes) + " byte row");

    bool refused = true;
    // 264 channels are 33 bytes of bits rounded up to 40, and 256 are 32: one width too wide is one row too many
    if (dfold::note_plane_row(row, 264, 8, bits.data(), nb, 4, 0.0625f, "5a43dd85f6b147f4", 500, 4096ull, 1ull,
                              11ull, nerr) || nerr.find("another row's plane") == std::string::npos) {
        refused = false;
        std::printf("  plane width: %s\n", nerr.c_str());
    }
    if (dfold::note_plane_row(row, narrow, 8, bits.data(), nb + 8, 4, 0.0625f, "5a43dd85f6b147f4", 500, 4096ull,
                              1ull, 11ull, nerr) || nerr.find("another row's plane") == std::string::npos) {
        refused = false;
        std::printf("  plane bit count: %s\n", nerr.c_str());
    }
    if (dfold::note_plane_row(row, narrow, 8, nullptr, nb, 4, 0.0625f, "5a43dd85f6b147f4", 500, 4096ull, 1ull,
                              11ull, nerr) || nerr.find("plane bits") == std::string::npos) {
        refused = false;
        std::printf("  no bits at all: %s\n", nerr.c_str());
    }
    for (const int bad_plane : {-1, 32}) {
        if (dfold::note_plane_row(row, narrow, 8, bits.data(), nb, bad_plane, 0.0625f, "5a43dd85f6b147f4", 500,
                                  4096ull, 1ull, 11ull, nerr) ||
            nerr.find("outside the 0 to 31") == std::string::npos) {
            refused = false;
            std::printf("  plane %d: %s\n", bad_plane, nerr.c_str());
        }
    }
    {
        const float bad_units[] = {0.0f, std::numeric_limits<float>::quiet_NaN(),
                                   std::numeric_limits<float>::infinity()};
        for (const float u : bad_units) {
            if (dfold::note_plane_row(row, narrow, 8, bits.data(), nb, 4, u, "5a43dd85f6b147f4", 500, 4096ull, 1ull,
                                      11ull, nerr) || nerr.find("is not a difference") == std::string::npos) {
                refused = false;
                std::printf("  unit %g: %s\n", (double) u, nerr.c_str());
            }
        }
    }
    if (dfold::note_plane_row(row, narrow, 8, bits.data(), nb, 4, 1.0e29f, "5a43dd85f6b147f4", 500, 4096ull, 1ull,
                              11ull, nerr) || nerr.find("too large a scale") == std::string::npos) {
        refused = false;
        std::printf("  unreachable plane: %s\n", nerr.c_str());
    }
    if (dfold::note_plane_row(row, narrow, 8, bits.data(), nb, 4, 0.0625f, "5a43dd85f6b147f45a43dd85", 500, 4096ull,
                              1ull, 11ull, nerr) || nerr.find("16 hex characters") == std::string::npos) {
        refused = false;
        std::printf("  wrong digest: %s\n", nerr.c_str());
    }
    if (dfold::note_plane_row(row, narrow, 8, bits.data(), nb, 4, 0.0625f, "5a43dd85f6b147f4", -1, 4096ull, 1ull,
                              11ull, nerr) || nerr.find("a base nobody can name") == std::string::npos) {
        refused = false;
        std::printf("  unnamed base: %s\n", nerr.c_str());
    }
    std::string over_err;
    if (dfold::note_plane_row(kNL * kNEXP, narrow, 8, bits.data(), nb, 4, 0.0625f, "5a43dd85f6b147f4", 500,
                              4096ull, 1ull, 11ull, over_err) ||
        over_err.find("outside a ledger") == std::string::npos) {
        refused = false;
        std::printf("  outside the ledger: %s\n", over_err.c_str());
    }
    check(refused, "every mismatch a plane row can carry is refused with the words for it");

    dfold::Entry after;
    check(dfold::get_row(row, after) && after.usable && after.kind == 2 && after.unit == 0.0625f &&
              after.plane_index == 4 && after.bits.size() == nb && after.gen == 11ull,
          "and a refusal leaves the plane noted before it standing, not half-written");
}

// ------------------------------------------------------------------ 6 and 7. the registry
static void registry_check() {
    check(dfold::on(), "FNX_PF_DELTA_FOLD=1 is on");
    check(dfold::rank_cap() == 8, "the rank cap is 8");
    check(dfold::mib_cap() == 128u * 1024u * 1024u, "the MiB cap is 128");
    check(!dfold::knob_says("0") && !dfold::knob_says("11") && !dfold::knob_says("") && dfold::knob_says("1"),
          "and on means exactly one character: 1");

    // Which row may fold at all (Step 8b-3b). The desk run of 2026-12-29 died on the `off >= 0` half of the rule
    // fold_plan() has always asked: a hot seat the arena holds carries no offset, because its row is not streaming,
    // and a 19 to 48 token prompt streams nothing at all -- the Step 3 run prints "3060 experts to card 2
    // (3060 resident, 0 streamed" beside its 4-row and 62-row passes
    // (logs/tmp/gatec_step1/run/20261222-133005/s3bon/strata-tp.log:160,171). FNX_PF_DELTA_FOLD_SEAT off has to
    // leave that rule exactly as it was; on has to admit the arena's row and still refuse a row nobody runs.
    check(!dfold::row_is_candidate(false, true, -1) && !dfold::row_is_candidate(false, false, 0),
          "off, only a row the tier runs *and* streams is a candidate -- the line fold_plan() had");
    check(dfold::row_is_candidate(false, true, 0) && dfold::row_is_candidate(false, true, 4096),
          "a row streaming at any offset is a candidate off, as it always was");
    check(dfold::row_is_candidate(true, true, -1),
          "on, a seat standing in the arena (offset < 0) is a candidate too: its base is already on the device");
    check(!dfold::row_is_candidate(true, false, -1) && !dfold::row_is_candidate(true, false, 12),
          "and the door never admits a row the tier is not running this pass");
    for (long long off = -3; off <= 3; ++off) {
        if (dfold::row_is_candidate(false, true, off) != (off >= 0))
            check(false, "off, the rule is still `taken && off >= 0` at offset " + std::to_string(off));
        if (dfold::row_is_candidate(true, true, off) != true)
            check(false, "on, a row the tier runs is a candidate at offset " + std::to_string(off));
    }

    Shape sh;
    sh.ffn = 64;
    sh.n_in = 64;
    std::string err;
    if (!sh.build({{0, 32}, {32, 64}}, err)) {
        check(false, "registry shape: " + err);
        return;
    }
    const long long chans = (long long) sh.geo.chans;
    std::vector<float> basis((std::size_t) 8 * (std::size_t) chans, 0.f);
    for (std::size_t i = 0; i < basis.size(); ++i) basis[i] = (float) ((int) (i % 7) - 3) * 0.01f;

    dfold::reset_rows(64);
    check(dfold::rows() == 64, "a ledger of 64 rows");

    const int bi = dfold::add_basis(basis.data(), basis.size() * sizeof(float), 8, chans, "asset.bank128", err);
    check(bi >= 0, "a basis of 8 vectors is registered" + (err.empty() ? err : ": " + err));
    check(dfold::add_basis(basis.data(), basis.size() * sizeof(float), 8, chans, "asset.bank128", err) == bi,
          "and the same bank asked twice does not register it twice");
    err.clear();
    check(dfold::add_basis(basis.data(), basis.size() * sizeof(float) - 4, 8, chans, "other.bank128", err) < 0,
          "a basis whose bytes are not rank * chans is refused");
    check(!err.empty(), "with the two widths named");
    err.clear();
    std::vector<float> nanb = basis;
    nanb[3] = std::numeric_limits<float>::quiet_NaN();
    check(dfold::add_basis(nanb.data(), nanb.size() * sizeof(float), 8, chans, "nan.bank128", err) < 0,
          "a basis carrying a value that is not a number is refused, not stored");

    // The name a bank really writes for a base is the CRC-64/XZ of its row: 16 hex characters, exactly as
    // bank128.hpp:592 formats it and delta_decode.hpp:173 reads it back.  A 32-character digest is a name from a
    // scheme this tree never had, and asking for one refused both low-rank rows of a real bank
    // (run/20261222-013741/s3aon/strata-tp.log:154-155).
    const char* dig = "5a43dd85f6b147f4";
    float coef[8] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
    err.clear();
    check(dfold::note_row(9, 8, chans, sh.ffn, bi, coef, dig, 41, 1234, 0xa5ull, 3, err),
          "a row of rank 8 is noted" + (err.empty() ? err : ": " + err));
    dfold::Entry e;
    check(dfold::get_row(9, e) && e.usable && e.rank == 8 && e.base_row == 41 && e.row_bytes == 1234 &&
              e.base_crc == 0xa5ull,
          "and the row answers with everything a plan has to check");
    check(std::strcmp(e.digest, dig) == 0, "including the digest, unchanged");

    err.clear();
    check(!dfold::note_row(10, 9, chans, sh.ffn, bi, coef, dig, 41, 1234, 0xa5ull, 3, err),
          "rank 9 is above the cap and refused");
    check(!err.empty(), "and says which knob set the cap");
    err.clear();
    check(!dfold::note_row(10, 8, chans + 1, sh.ffn, bi, coef, dig, 41, 1234, 0xa5ull, 3, err),
          "a row over a basis of another width is refused");
    check(!dfold::get_row(10, e), "and leaves the row unnoted rather than half-noted");
    err.clear();
    check(!dfold::note_row(11, 8, chans, sh.ffn, bi, coef, "0123", 41, 1234, 0xa5ull, 3, err),
          "a digest shorter than the 16 hex characters of a CRC-64/XZ is refused");
    err.clear();
    check(!dfold::note_row(11, 8, chans, sh.ffn, bi, coef, "5a43dd85f6b147f", 41, 1234, 0xa5ull, 3, err),
          "and so is one character short of one");
    err.clear();
    check(!dfold::note_row(11, 8, chans, sh.ffn, bi, coef, "5a43dd85f6b147f40", 41, 1234, 0xa5ull, 3, err),
          "and one character over");
    err.clear();
    check(!dfold::note_row(11, 8, chans, sh.ffn, bi, coef, "0123456789abcdef0123456789abcdef", 41, 1234, 0xa5ull, 3, err),
          "and the 32-character shape this ledger used to demand: nothing writes it, and a longer copy would have "
          "read 16 bytes past a 17-byte string");
    err.clear();
    check(!dfold::note_row(11, 8, chans, sh.ffn, bi, coef, "", 41, 1234, 0xa5ull, 3, err),
          "an empty name is refused, which is how the evac book spells an unnamed base too");
    err.clear();
    check(!dfold::note_row(11, 8, chans, sh.ffn, bi, coef, nullptr, 41, 1234, 0xa5ull, 3, err),
          "and so is no name at all");
    err.clear();
    check(!dfold::note_row(11, 8, chans, sh.ffn, bi, coef, "5a43dd85f6b147g4", 41, 1234, 0xa5ull, 3, err),
          "sixteen characters that are not hex are refused");
    err.clear();
    check(!dfold::note_row(11, 8, chans, sh.ffn, bi, coef, "5A43DD85F6B147F4", 41, 1234, 0xa5ull, 3, err),
          "and so is the same number spelled with capitals, which no writer in this tree produces");
    err.clear();
    check(dfold::digest_hex_ok("0000000000000000") && !dfold::digest_hex_ok(nullptr),
          "the digest test itself: all zeros is a name, no string is not");
    err.clear();
    {
        // The flag a plan asks for must survive an empty table and answer for a sized one: fold_setup() is what
        // sizes it, so the off path has no table at all and the on path has one row per expert of every layer.
        std::vector<unsigned char> sized(64, 0);
        sized[7] = 1;
        check(dfold::row_folds(sized, 7) == 1 && dfold::row_folds(sized, 6) == 0 && dfold::row_folds(sized, 64) == 0,
              "row_folds answers a sized table row for row, and says whole past the end");
    }
    err.clear();
    check(!dfold::note_row(11, 8, chans, sh.ffn, bi, coef, dig, -1, 1234, 0xa5ull, 3, err),
          "and so is a base row nobody named");
    err.clear();
    float badcoef[8];
    std::memcpy(badcoef, coef, sizeof(badcoef));
    badcoef[2] = std::numeric_limits<float>::quiet_NaN();
    check(!dfold::note_row(12, 8, chans, sh.ffn, bi, badcoef, dig, 41, 1234, 0xa5ull, 3, err),
          "a coefficient that is not a number is refused");
    err.clear();
    // The cap is a float-range promise, not a taste for small numbers: the row's terms reach
    // |coef| * max|basis| summed over the rank, and a reach past 1e30 leaves no room for the row's own
    // accumulation. 1e32 with a 0.03 basis reaches 2.4e30 and is refused; 1e29 reaches 2.4e27 and is not.
    float huge[8];
    for (int j = 0; j < 8; ++j) huge[j] = 1.0e32f;
    check(!dfold::note_row(12, 8, chans, sh.ffn, bi, huge, dig, 41, 1234, 0xa5ull, 3, err),
          "and so is one whose terms could reach past what a float can add onto a weight");
    check(!dfold::get_row(12, e), "and neither row is left half-written");
    err.clear();
    float big[8];
    for (int j = 0; j < 8; ++j) big[j] = 1.0e29f;
    check(dfold::note_row(14, 8, chans, sh.ffn, bi, big, dig, 41, 1234, 0xa5ull, 3, err),
          "a reach a float still holds is accepted by that cap" + (err.empty() ? err : ": " + err));

    err.clear();
    check(!dfold::note_row(13, 8, chans, sh.ffn + 1, bi, coef, dig, 41, 1234, 0xa5ull, 3, err) == false,
          "a row at another FF width is accepted here and refused by the plan, which owns the width");
    check(!dfold::get_row(4, e), "a row nobody noted answers no");

    // 7. the mark and the undo
    check(dfold::mark_unusable(9, dfold::Why::Marked), "a row the kernel marked stops folding");
    check(dfold::get_row(9, e) && !e.usable && e.why == dfold::Why::Marked, "and says which mark stopped it");
    check(!dfold::mark_unusable(4, dfold::Why::Marked), "and an ordinary expert cannot be marked, because there is"
                                                        " no difference on it to mark");
    check(dfold::forget_row(13, 3), "a graduation taken back at its own generation forgets the row");
    check(dfold::note_row(14, 8, chans, sh.ffn, bi, coef, dig, 41, 1234, 0xa5ull, 9, err), "a newer generation notes");
    check(!dfold::forget_row(14, 5), "and an older one's undo leaves it alone, as the ledger does");
    check(dfold::forget_row(14, 9), "while the generation that wrote it can take it back");
    check(!dfold::get_row(14, e), "and then the plan carries that row whole");
}

// ------------------------------------------------------------------ 16. handing the ledger back while the process serves
//
// Step 8b-3. A distilled difference used to be a restart: FNX_PF_DELTA_FOLD_SRC had exactly one reader per process
// (engine.cu's nat_fold_src_note, gated by NatState::fold_src_done), so the desk pilot of 2026-12-28 booted a third
// engine to fold the row it had just written (logs/tmp/s8b2_pilot/strata-tp.log:2458). The host half of the swap is
// here: clear_all() gives the ledger back, and counts() says what a ledger is worth - including whether a registered
// difference carries a value at all, which is the question the desk run could only answer by reading an engine's
// "1 row(s) noted" beside a tier's "fnx: l2pf: fold: off" (logs/work.log:20217-20220).
//
// The one detail that makes clear_all() load-bearing rather than tidy: add_basis() dedupes on (src, rank, chans), so
// a re-distilled bank written at a path this process has already read would keep pointing at the vectors it replaced
// and the tier would fold yesterday's difference while reporting today's row.
static void hot_swap_check() {
    ::setenv("FNX_PF_DELTA_FOLD", "1", 1);
    Shape sh;
    sh.ffn = 64;
    sh.n_in = 64;
    std::string err;
    if (!sh.build({{0, 32}, {32, 64}}, err)) {
        check(false, "hot swap shape: " + err);
        return;
    }
    const long long chans = (long long) sh.geo.chans;
    const char* dig = "5a43dd85f6b147f4";
    std::vector<float> first((std::size_t) 8 * (std::size_t) chans, 0.f);
    std::vector<float> again = first;
    for (std::size_t i = 0; i < first.size(); ++i) {
        first[i] = (float) ((int) (i % 7) - 3) * 0.01f;
        again[i] = (float) ((int) (i % 5) - 2) * 0.02f;
    }
    float coef[8] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
    float none[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // The sections above left a registry of their own bases and masks behind, and clear_all() is what empties it;
    // until it runs, a basis count is only meaningful as a difference.
    const dfold::Counts before = dfold::counts();
    dfold::reset_rows(64);
    const int b1 = dfold::add_basis(first.data(), first.size() * sizeof(float), 8, chans, "grown.bank128", err);
    check(b1 >= 0, "a difference bank registers its basis" + (err.empty() ? err : ": " + err));
    check(dfold::note_row(20, 8, chans, sh.ffn, b1, coef, dig, 41, 1234, 0xa5ull, 3, err),
          "and one of its rows is noted" + (err.empty() ? err : ": " + err));
    check(dfold::note_row(21, 8, chans, sh.ffn, b1, none, dig, 41, 1234, 0xa5ull, 3, err),
          "and a row whose difference is all zeros is noted too, because nothing refused it");

    // 16a. what the ledger is worth - the three questions a seat count cannot answer apart
    {
        const dfold::Counts c = dfold::counts();
        check(c.rows == 64, "the table's size is the ledger's size, noted or not");
        check(c.noted == 2 && c.seats == 2, "two rows carry a registered difference, and both are still usable");
        check(c.nonzero == 1 && c.zero == 1,
              "one of them moves an answer and one adds nothing: a seat count alone says nothing about that");
        check(c.bases == before.bases + 1, "and one more basis, registered once and shared by both rows of one bank");
    }

    // 16b. the trap clear_all() exists for: asked twice at one path, the registry answers with what it read first
    {
        err.clear();
        const int same = dfold::add_basis(again.data(), again.size() * sizeof(float), 8, chans, "grown.bank128", err);
        check(same == b1, "the same bank path asked twice answers with the index it already had");
        const dfold::Basis* held = dfold::basis_at(same);
        check(held && held->v == first,
              "and with the vectors it read the first time - so a re-distilled bank without a hand-back folds the "
              "difference it replaced, which is the bug this whole step hangs on");
    }

    // 16c. give it back
    {
        dfold::clear_all();
        const dfold::Counts z = dfold::counts();
        check(dfold::rows() == 0 && z.rows == 0, "the rows go back");
        check(z.bases == 0 && z.masks == 0,
              "and the bases and channel lists go with them: they are keyed to the ledger that registered them");
        check(z.noted == 0 && z.seats == 0 && z.nonzero == 0 && z.zero == 0, "and every column answers zero");
        dfold::Entry e;
        check(!dfold::get_row(20, e), "yesterday's row answers no more");
        check(dfold::basis_at(b1) == nullptr, "and yesterday's basis index names nothing, rather than an old vector set");
    }

    // 16d. read the newer ledger through the same door the boot used
    {
        dfold::ensure_rows(2, 32);   // the reload path re-sizes beside the note (engine.cu:2039)
        check(dfold::rows() == 64, "the ledger is sized for the model again before a row is noted");
        err.clear();
        const int b2 = dfold::add_basis(again.data(), again.size() * sizeof(float), 8, chans, "grown.bank128", err);
        check(b2 >= 0, "the re-distilled bank registers again under the path it already had" +
                       (err.empty() ? err : ": " + err));
        const dfold::Basis* fresh = dfold::basis_at(b2);
        check(fresh && fresh->v == again, "and it carries today's vectors, not the ones the closed window left");
        check(dfold::note_row(20, 8, chans, sh.ffn, b2, coef, dig, 41, 1234, 0xb7ull, 7, err),
              "a row of the new ledger is noted" + (err.empty() ? err : ": " + err));
        dfold::Entry e;
        check(dfold::get_row(20, e) && e.usable && e.basis == b2 && e.gen == 7ull,
              "and reads back against the new basis and the new generation");
        const dfold::Counts c = dfold::counts();
        check(c.rows == 64 && c.noted == 1 && c.nonzero == 1 && c.zero == 0 && c.bases == 1,
              "and the ledger's book says one difference, carrying a value");
        // the way back: the same door, the boot's own numbers, no restart between
        dfold::clear_all();
        dfold::ensure_rows(2, 32);
        const int b3 = dfold::add_basis(first.data(), first.size() * sizeof(float), 8, chans, "grown.bank128", err);
        check(b3 >= 0 && dfold::note_row(20, 8, chans, sh.ffn, b3, coef, dig, 41, 1234, 0xa5ull, 3, err),
              "rolling back re-reads the boot's own bank through the same door");
        const dfold::Basis* back = dfold::basis_at(b3);
        check(back && back->v == first, "and the tier is left holding the vectors the boot held");
    }

    // 16e. a value per kind: "all zeros" means something different for each of the three addable tags
    {
        dfold::Entry lr;
        lr.kind = 0;
        lr.rank = 8;
        check(!dfold::entry_carries_a_value(lr), "a low-rank row of all-zero coefficients adds itself onto nothing");
        lr.coef[7] = 1.f;
        check(dfold::entry_carries_a_value(lr), "and one coefficient is enough for it to add");
        dfold::Entry ch;
        ch.kind = 1;
        ch.vals = {0.f, 0.f, 0.f};
        check(!dfold::entry_carries_a_value(ch), "a masked row of all-zero channel values does the same");
        ch.vals[1] = 0.5f;
        check(dfold::entry_carries_a_value(ch), "and one channel float is enough there");
        dfold::Entry pl;
        pl.kind = 2;
        pl.unit = 0.f;
        check(!dfold::entry_carries_a_value(pl), "a plane with a unit of zero is worth zero whatever its bits are");
        pl.unit = 0.0625f;
        check(dfold::entry_carries_a_value(pl), "while a unit that is a number is worth something");
        dfold::Entry no;
        check(!dfold::entry_carries_a_value(no), "and a row with no rank named carries nothing");
    }
}

// ------------------------------------------------------------------ 8. where a base sits in the queue
static void class_check() {
    using namespace fnx::l2::bankcls;
    check(known(DeltaBaseRo) && !known(Count), "DELTA_BASE_RO is in the dictionary and its bounds are kept");
    check(evict_rank(Free) == 0, "an empty seat goes first");
    check(evict_rank(TeacherRo) == evict_rank(ImgCoreRo) && evict_rank(ImgCoreRo) == evict_rank(AudioCoreRo),
          "the three read-only cores are one rank apart from each other");
    check(evict_rank(ColdStream) < evict_rank(DeltaBaseRo), "a base outlives a slot that has streamed past");
    check(evict_rank(DeltaBaseRo) < evict_rank(L2Cold), "and a base leaves before the model's own overflow row");
    check(evict_rank(L2Cold) < evict_rank(L2Hot), "and the hot band leaves last of all");
    check(!is_foreign(DeltaBaseRo), "a base is the model's own byte, not an outsider's borrowable room");
    check(through_gate(DeltaBaseRo, true) == 1 && through_gate(DeltaBaseRo, false) == 1,
          "and it is never 'streamed past', which is the opposite of what a base is for");
    unsigned char k = 0;
    check(kind_from_name("DELTA_BASE_RO", k) && k == DeltaBaseRo, "a declaration by name lands on the class");
    check(std::strcmp(name_of(DeltaBaseRo), "DELTA_BASE_RO") == 0, "and the name round trips");
    check(!kind_from_name("", k) && !kind_from_name("FREE", k), "nobody may claim an empty seat");

    const unsigned char crossed[2] = {1, 0};
    const unsigned char declared[2] = {DeltaBaseRo, DeltaBaseRo};
    unsigned char cls[2] = {0, 0};
    assign(cls, 2, crossed, declared, 0);
    check(cls[0] == L2Cold, "a bank the model is standing on keeps the model's class, whatever a caller called it");
    check(cls[1] == DeltaBaseRo, "and one it is not keeps the declaration");
    Tally tally;
    tally.count_of(cls, 2);
    check(tally.of(DeltaBaseRo) == 1 && tally.of(L2Cold) == 1, "and the tally counts both");
    check(tally.line().find("DELTA_BASE_RO:1") != std::string::npos, "and the status line carries it, comma joined");
}

// ------------------------------------------------------------------ 11. the composition, said twice
//
// delta_decode.hpp composes a delta row one channel at a time in double (Step 2b, the seat path); delta_apply.hpp
// answers the same sum one band element at a time in float (Step 3a, what k_delta_apply repeats on a card). They
// are two steps written by two hands, and a seat composed one way with a streamed row added the other way would be
// one model scoring one row twice. The tolerance below is the rounding of an fp32 result of an fp64 sum, not a
// fudge: every term here is under 0.02 x 0.3, so both sides land within a couple of ulps of the same float.
static void decode_parity_check() {
    Shape sh;
    sh.ffn = 64;
    sh.n_in = 64;
    std::string err;
    if (!sh.build({{0, 32}, {32, 64}}, err)) {
        check(false, "compose shape: " + err);
        return;
    }
    const std::size_t chans = sh.geo.chans;
    for (int rank : {1, 4}) {
        std::vector<float> basis((std::size_t) rank * chans);
        unsigned long long x = 0x9e3779b97f4a7c15ull + (unsigned long long) rank * 104729ull;
        auto rnd = [&]() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            return (float) (((double) (x >> 11) / 9007199254740992.0) * 2.0 - 1.0);
        };
        for (std::size_t i = 0; i < basis.size(); ++i) basis[i] = rnd() * 0.02f;
        std::vector<float> coef((std::size_t) rank);
        for (int j = 0; j < rank; ++j) coef[j] = rnd() * 0.3f;

        // a difference of nothing composes to nothing at all, on either side of the boundary between the steps
        std::vector<float> zero_coef((std::size_t) rank, 0.f), zero_row(chans, 7.f);
        fnx::delta::lowrank_compose_row(zero_coef.data(), basis.data(), rank, chans, zero_row.data());
        bool zero_exact = true;
        for (std::size_t c = 0; c < chans; ++c) zero_exact = zero_exact && zero_row[c] == 0.0f;
        check(zero_exact, "rank " + std::to_string(rank) + ": a difference of nothing composes to nothing at all");

        std::vector<float> composed(chans, 12345.f);
        fnx::delta::lowrank_compose_row(coef.data(), basis.data(), rank, chans, composed.data());

        DeltaTab t;
        t.basis = basis.data();
        t.chans = (long long) chans;
        t.rank = rank;
        t.ok = 1;
        for (int j = 0; j < rank; ++j) t.coef[j] = coef[j];

        long long sampled = 0, worst_at = -1;
        double worst = 0.0;
        for (int which = 0; which < 2; ++which) {
            DeltaBand b;
            std::string berr;
            const bool ok = which ? dfold::band_dn(sh.geo, 0, b, berr) : dfold::band_gu(sh.geo, 0, b, berr);
            if (!ok) {
                check(false, std::string("compose band ") + (which ? "dn" : "gu") + ": " + berr);
                continue;
            }
            for (long long r = 0; r < b.rows_out; ++r)
                for (long long c = 0; c < b.ncols; ++c) {
                    const long long w = fnx::da_wide(b, r, c);
                    if (w < 0 || (std::size_t) w >= chans) {
                        check(false, "a band element points outside the row the delta was measured over");
                        continue;
                    }
                    const double mine = (double) fnx::da_delta_at(b, t, r, c);
                    const double theirs = (double) composed[(std::size_t) w];
                    const double d = std::fabs(mine - theirs);
                    if (d > worst) {
                        worst = d;
                        worst_at = w;
                    }
                    ++sampled;
                }
        }
        check(sampled > 0 && worst <= 1.0e-6,
              "rank " + std::to_string(rank) + ": " + std::to_string(sampled) +
                  " band channels answer the same float both ways (largest difference " + std::to_string(worst) +
                  " at channel " + std::to_string(worst_at) + ")");
    }
}

// ------------------------------------------------------------------ 12. the ledger of streamed rows
//
// FNX_PF_DELTA_FOLD_SRC (Step 3b-1) is the asset that tells a tier which rows may travel as a base plus a
// difference without anybody seating them. Everything the engine refuses at the boundary is refused here first, with
// the same words, because an asset with a typo in it is an asset that quietly stopped folding.
static void stream_ledger_check() {
    constexpr int kNL = 48, kNEXP = 512;
    const long long ln = 3;
    std::string err;
    dfold::SrcRow sr;

    if (dfold::parse_src_line("layer=47 expert=500 row=500 tag=LOWRANK_DELTA bank=/tmp/a/gatec-s2-zero-0000.bank128 "
                              "base=/tmp/a/gatec-l47-0000.bank128 quant=iq3_s digest=5a43dd85f6b147f4",
                              ln, kNL, kNEXP, sr, err)) {
        check(sr.layer == 47 && sr.expert == 500 && sr.row_id == 500 && sr.tag == "LOWRANK_DELTA" &&
                  sr.bank == "/tmp/a/gatec-s2-zero-0000.bank128" && sr.base == "/tmp/a/gatec-l47-0000.bank128" &&
                  sr.quant == "iq3_s" && sr.digest == "5a43dd85f6b147f4",
              "a fold source line reads back what it says");
    } else {
        check(false, "a whole fold source line refused: " + err);
    }

    // Step 3b' admits the third tag at the line too.  Whether the *bank* behind the line is foldable is a different
    // question -- a plane is bits, and bits are only worth something at an output when the index names the unit they
    // add -- and that question is answered where the bank is open, not here (engine.cu's foldsrc note).
    {
        dfold::SrcRow pl;
        std::string perr;
        if (!dfold::parse_src_line("layer=47 expert=503 row=503 tag=BITPLANE_SLICE "
                                   "bank=/tmp/a/gatec-s2-plane-0000.bank128 base=/tmp/a/gatec-l47-0010.bank128 "
                                   "quant=iq4_xs digest=5a43dd85f6b147f4",
                                   ln, kNL, kNEXP, pl, perr)) {
            check(false, "a BITPLANE_SLICE fold source line refused: " + perr);
        } else {
            check(pl.tag == "BITPLANE_SLICE" && pl.layer == 47 && pl.expert == 503 && pl.row_id == 503 &&
                      pl.digest == "5a43dd85f6b147f4",
                  "a plane line reads back what it says, and asks nothing of the line that a bank cannot answer");
        }
    }

    struct Bad {
        const char* line;
        const char* wants;
    };
    static const Bad BAD[] = {
        {"layer=47 expert=500 row=500 tag=LOWRANK_DELTA bank=a.bank128 base=b.bank128 seat=3", "key this engine"},
        {"layer=47 expert=500 row=500 tag=LOWRANK_DELTA bank=a.bank128", "no base="},
        {"layer=47 expert=500 row=500 tag=LOWRANK_DELTA base=b.bank128", "no bank="},
        {"expert=500 row=500 tag=LOWRANK_DELTA bank=a.bank128 base=b.bank128", "no layer and expert"},
        {"layer=48 expert=500 row=500 tag=LOWRANK_DELTA bank=a.bank128 base=b.bank128", "48 x 512"},
        {"layer=47 expert=-1 row=500 tag=LOWRANK_DELTA bank=a.bank128 base=b.bank128", "48 x 512"},
        {"layer=47 expert=500 tag=LOWRANK_DELTA bank=a.bank128 base=b.bank128", "no row of it"},
        {"layer=47 expert=500 row=500 tag=LOWRANK_DELTA bank=a.bank128 base=b.bank128 digest=5a43dd85", "16 hex"},
        {"layer=47 expert=500 row=500 tag=LOWRANK_DELTA bank=a.bank128 base=b.bank128 digest=5A43DD85F6B147F4",
         "16 hex"},   // bank128.hpp:494 writes a digest lowercase: two spellings of one base are two names for it
        {"layer=47 expert=500 row=500 tag=NOT_A_TAG bank=a.bank128 base=b.bank128", "bank128 dictionary"},
        {"layer=47 expert=500 row=500 tag=GGUF_ROW bank=a.bank128 base=b.bank128", "difference tag"},
        {"layer=47 expert=500 row=500 tag=RAW bank=a.bank128 base=b.bank128", "difference tag"},
        {"layer=47 expert=500 row=500 tag=SAFETENSORS_TENSOR bank=a.bank128 base=b.bank128", "difference tag"},
        {"layer=47 expert=500 row=500 bank=a.bank128 base=b.bank128", "no format_tag"},
        {"layer=47 expert=500 row=500 tag=LOWRANK_DELTA bank=a.bank128 base=b.bank128 # a trailing word",
         "not a key=value pair"},
    };
    for (const Bad& b : BAD) {
        dfold::SrcRow bad;
        std::string berr;
        const bool ok = dfold::parse_src_line(b.line, ln, kNL, kNEXP, bad, berr);
        check(!ok && berr.find(b.wants) != std::string::npos,
              std::string("a line refused with the reason: ") + b.line + " -> " + (ok ? "(accepted)" : berr));
    }

    // the file itself: comments and blanks skipped, line numbers kept, and one typo stopping the whole ledger
    const std::string path = std::string("/tmp/delta_fold_src_") + std::to_string((long) ::getpid()) + ".txt";
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        check(f != nullptr, "a fold source ledger can be written for the reader to read");
        if (f) {
            std::fprintf(f,
                         "# Step 3b-1: two streamed rows, one a difference of nothing and one rank 1\n"
                         "\n"
                         "layer=47 expert=500 row=500 tag=LOWRANK_DELTA bank=/tmp/a/zero.bank128 "
                         "base=/tmp/a/l47.bank128\n"
                         "   layer=47 expert=501 row=501 tag=LOWRANK_DELTA bank=/tmp/a/rank1.bank128 "
                         "base=/tmp/a/l47.bank128 digest=5a43dd85f6b147f4\n"                         "# a comment leads a line; a word that is not a pair is a refusal\n"
                         "# and a comment at the end\n");
            std::fclose(f);
        }
        std::vector<dfold::SrcRow> rows;
        if (dfold::load_src(path, kNL, kNEXP, rows, err)) {
            check(rows.size() == 2 && rows[0].line == 3 && rows[1].line == 4 && rows[1].expert == 501 &&
                      rows[1].digest == "5a43dd85f6b147f4",
                  "a ledger reads back its rows and keeps the line numbers it refuses by (" +
                      std::to_string(rows.size()) + " rows)");
        } else {
            check(false, "a ledger of two rows refused: " + err);
        }

        if ((f = std::fopen(path.c_str(), "wb")) != nullptr) {
            std::fprintf(f, "layer=47 expert=500 row=500 tag=LOWRANK_DELTA bank=a base=b\n"
                            "layer=47 expert=501 row=501 tag=LOWRANK_DELTA bank=a base=b seat=3\n");
            std::fclose(f);
            std::vector<dfold::SrcRow> rows2;
            const bool ok = dfold::load_src(path, kNL, kNEXP, rows2, err);
            check(!ok && rows2.empty() && err.find("line 2") != std::string::npos,
                  "one bad line stops the ledger and says which one: " + (ok ? "(accepted)" : err));

            std::vector<dfold::SrcRow> rows3;
            const bool gone = dfold::load_src(path + ".not-there", kNL, kNEXP, rows3, err);
            check(!gone && err.find("no fold source ledger") != std::string::npos,
                  "a missing ledger is named, not ignored: " + (gone ? "(accepted)" : err));
        }
        std::remove(path.c_str());
    }

    // and a row that parses really lands in the ledger a plan reads, at the flattened number the tier asks by
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (f) {
            std::fprintf(f, "layer=47 expert=500 row=500 tag=LOWRANK_DELTA bank=a-zero.bank128 base=b-l47.bank128\n");
            std::fclose(f);
        }
        std::vector<dfold::SrcRow> rows;
        if (!dfold::load_src(path, kNL, kNEXP, rows, err)) {
            check(false, "a one-line ledger refused: " + err);
        } else {
            const dfold::SrcRow& one = rows[0];
            const int arow = one.layer * kNEXP + one.expert;
            dfold::ensure_rows(kNL, kNEXP);
            std::vector<float> bv(64, 0.0125f);
            std::string berr;
            const int bi = dfold::add_basis(bv.data(), bv.size() * sizeof(float), 1, 64, "a-zero.bank128", berr);
            const float cf[1] = {0.25f};
            std::string nerr;
            const bool noted =
                dfold::note_row(arow, 1, 64, 8, bi, cf, "5a43dd85f6b147f4", one.row_id, 64ull, 0x5a43dd85f6b147f4ull,
                                7ull, nerr);
            dfold::Entry e;
            const bool readable = dfold::get_row(arow, e);
            check(arow == 24564, "the layer and expert an asset names flatten to the row the tier plans on");
            check(bi >= 0 && noted && readable && e.usable && e.rank == 1 && e.chans == 64 &&
                      std::string(e.digest) == "5a43dd85f6b147f4" && e.base_row == one.row_id && e.gen == 7ull,
                  "a streamed row that parsed is a row a plan may add at row 24564: " + nerr);

            std::string over_err;
            const bool over =
                dfold::note_row(kNL * kNEXP, 1, 64, 8, bi, cf, "5a43dd85f6b147f4", 0, 64ull, 1ull, 7ull, over_err);
            dfold::Entry out;
            const bool overread = dfold::get_row(kNL * kNEXP, out);
            check(!over && !overread && over_err.find("outside a ledger") != std::string::npos,
                  "a row outside the ledger is refused with both figures: " + over_err);

            const bool back = dfold::forget_row(arow, 7ull);
            dfold::Entry again;
            check(back && !dfold::get_row(arow, again), "a streamed row handed back stops folding");
        }
        std::remove(path.c_str());
    }
}

// ------------------------------------------------------------------ 15. one ledger, three addable tags
//
// 3b-1 admitted a LOWRANK_DELTA, 3b-2 an ACTIVE_CHAN_DELTA, and 3b' a BITPLANE_SLICE now that its index names the
// unit a set bit adds.  A mixed ledger asks three questions in one place, and each has exactly one answer here:
//   * which tags a streamed row may be answered with at all (src_tag_ok, the same answer engine.cu reads off a
//     bank's own .idx, so a line and a bank cannot claim different tags for one row);
//   * what one row's difference weighs (entry_payload_bytes -- the number fold_plan() measures the row against
//     before a byte of it is uploaded, and the number l2_evac_book.hpp then carries as the payload);
//   * whether a dense mask is refused honestly.  The real gatec-s2-active-0000 bank masks one channel in seven, which
//     is 2.68 MiB of floats over a row that is 2.54 MiB of quantized bytes: folding it ships more than streaming it,
//     and both ledgers have to say so in the same pass rather than one saying "folded" and the other "whole".
static void mixed_src_check() {
    constexpr int kNL = 48, kNEXP = 512;
    std::string err;
    dfold::SrcRow sr;
    if (!dfold::parse_src_line("layer=47 expert=502 row=502 tag=ACTIVE_CHAN_DELTA "
                               "bank=/tmp/a/gatec-s2-thin-0000.bank128 base=/tmp/a/gatec-l47-0010.bank128 "
                               "quant=iq4_xs digest=5a43dd85f6b147f4",
                               7, kNL, kNEXP, sr, err)) {
        check(false, "an ACTIVE_CHAN_DELTA fold source line refused: " + err);
    } else {
        check(sr.tag == "ACTIVE_CHAN_DELTA" && sr.layer == 47 && sr.expert == 502 && sr.row_id == 502 &&
                  sr.quant == "iq4_xs" && sr.digest == "5a43dd85f6b147f4",
              "an ACTIVE_CHAN_DELTA line reads back what it says, digest and all");
    }
    check(dfold::src_tag_ok(fnx::bank128::TagLowrankDelta) && dfold::src_tag_ok(fnx::bank128::TagActiveChanDelta) &&
              dfold::src_tag_ok(fnx::bank128::TagBitplaneSlice) && !dfold::src_tag_ok(fnx::bank128::TagRaw) &&
              !dfold::src_tag_ok(fnx::bank128::TagGgufRow) &&
              !dfold::src_tag_ok(fnx::bank128::TagSafetensorsTensor),
          "the tags a streamed row may be answered with are exactly the three differences, and no whole-row tag");

    // the width one row's difference carries, at this model's real row width (4,915,200 channels over a 2,662,400
    // byte iq4_xs row): 8 bytes for a rank 1 difference, 300 KiB for one channel in 64, and 2.68 MiB for one in 7
    dfold::ensure_rows(kNL, kNEXP);
    const long long wide = 4915200;
    const unsigned long long row_bytes = 2662400ull;   // gatec-l47-0010's own row, as its .idx writes it
    const std::size_t mask_bytes = ddec::delta_round8(((std::size_t) wide + 7u) / 8u);

    std::vector<unsigned char> thin(mask_bytes, 0);
    for (std::size_t c = 0; c < (std::size_t) wide; c += 64u) ddec::chan_put(thin.data(), c);
    std::string terr;
    const int ti = dfold::add_chan_mask(thin.data(), mask_bytes, wide, "gatec-s2-thin-0000.bank128", terr);
    const dfold::Chan* thin_cm = (ti >= 0) ? dfold::chan_at(ti) : nullptr;
    check(thin_cm != nullptr && thin_cm->w.size() == (std::size_t) ((wide + 63) / 64),
          "a one-in-64 mask over the real row width registers: " + terr);
    if (thin_cm) {
        std::vector<float> tv(thin_cm->w.size(), 2.0e-4f);
        std::string nerr;
        const bool noted = dfold::note_chan_row(24565, wide, 1024, ti, tv.data(), tv.size(), "5a43dd85f6b147f4", 505,
                                                row_bytes, 0x5a43dd85f6b147f4ull, 5ull, nerr);
        dfold::Entry e;
        const bool read = dfold::get_row(24565, e);
        const unsigned long long want_payload = ddec::delta_round8(thin_cm->w.size() * sizeof(float));
        check(noted && read && e.usable && e.kind == 1 && e.n_active == (long long) tv.size() &&
                  dfold::entry_payload_bytes(e) == want_payload && want_payload < e.row_bytes,
              "a sparse masked row weighs " + std::to_string(want_payload >> 20) +
                  " MiB against its row's 2 MiB, so it folds: " + nerr);
    }

    std::vector<unsigned char> dense(mask_bytes, 0);
    for (std::size_t c = 0; c < (std::size_t) wide; c += 7u) ddec::chan_put(dense.data(), c);
    std::string derr;
    const int di = dfold::add_chan_mask(dense.data(), mask_bytes, wide, "gatec-s2-active-0000.bank128", derr);
    const dfold::Chan* dense_cm = (di >= 0) ? dfold::chan_at(di) : nullptr;
    check(dense_cm != nullptr && dense_cm->w.size() == (std::size_t) ((wide + 6) / 7),
          "the real dense bank's mask registers too: " + derr);
    if (dense_cm) {
        std::vector<float> dv(dense_cm->w.size(), 2.0e-4f);
        std::string nerr;
        const bool noted = dfold::note_chan_row(24566, wide, 1024, di, dv.data(), dv.size(), "5a43dd85f6b147f4", 506,
                                                row_bytes, 0x5a43dd85f6b147f4ull, 5ull, nerr);
        dfold::Entry e;
        (void) dfold::get_row(24566, e);
        const unsigned long long want_payload = ddec::delta_round8(dense_cm->w.size() * sizeof(float));
        check(noted && dfold::entry_payload_bytes(e) == want_payload && want_payload >= e.row_bytes,
              "a one-in-seven masked row weighs " + std::to_string(want_payload) + " bytes against a " +
                  std::to_string(e.row_bytes) + " byte row, so neither ledger folds it: " + nerr);
    }

    // the low-rank row beside them: the same question, answered in bytes of coefficients instead of floats
    {
        const std::vector<float> bv((std::size_t) wide, 0.0125f);
        std::string berr;
        const int bi = dfold::add_basis(bv.data(), bv.size() * sizeof(float), 1, wide,
                                        "gatec-s2-zero-0000.bank128", berr);
        const float cf[1] = {0.25f};
        std::string nerr;
        const bool noted = dfold::note_row(24567, 1, wide, 1024, bi, cf, "5a43dd85f6b147f4", 507, row_bytes,
                                           0x5a43dd85f6b147f4ull, 5ull, nerr);
        dfold::Entry e;
        (void) dfold::get_row(24567, e);
        check(bi >= 0 && noted && e.usable && e.kind == 0 && dfold::entry_payload_bytes(e) == 8 &&
                  dfold::entry_payload_bytes(e) < e.row_bytes,
              "a rank 1 row of the same width weighs 8 bytes: " + nerr);
        check(!dfold::note_row(24568, 9, wide, 1024, bi, cf, "5a43dd85f6b147f4", 508, row_bytes, 1ull, 5ull, nerr),
              "and a rank above the cap is still refused, tag or no tag: " + nerr);
    }

    // the plane row beside them (Step 3b'): one bit per channel of an integer split over the real width, and the
    // unit that bit adds.  A slice is a third of the row it replaces, so it folds; the same slice cut over a row
    // narrower than its own bit list is the same tag with arithmetic that no longer pays, and it declines itself.
    {
        constexpr float kUnit = 9.5367431640625e-07f;   // 2^-20: a plane of a difference measured on weights of 1e-2
        std::vector<unsigned char> plbits(ddec::delta_round8(((std::size_t) wide + 7u) / 8u), 0);
        for (std::size_t c = 0; c < (std::size_t) wide; c += 3u) ddec::chan_put(plbits.data(), c);
        std::string nerr;
        const bool noted = dfold::note_plane_row(24569, wide, 1024, plbits.data(), plbits.size(), 0, kUnit,
                                                 "5a43dd85f6b147f4", 509, row_bytes, 0x5a43dd85f6b147f4ull, 5ull,
                                                 nerr);
        dfold::Entry e;
        (void) dfold::get_row(24569, e);
        const unsigned long long want_payload =
            ddec::delta_row_bytes(fnx::bank128::TagBitplaneSlice, 0, (std::size_t) wide, 0);
        check(noted && e.usable && e.kind == 2 && e.plane_index == 0 && e.unit == kUnit && e.rank == 0 &&
                  e.basis < 0 && e.chan < 0 && e.bits.size() == plbits.size() &&
                  dfold::entry_payload_bytes(e) == want_payload && want_payload < e.row_bytes,
              "a plane row weighs " + std::to_string(want_payload >> 20) + " MiB against its row's " +
                  std::to_string(row_bytes >> 20) + " MiB, so it folds: " + nerr);

        std::string werr;
        const bool thin = dfold::note_plane_row(24570, wide, 1024, plbits.data(), plbits.size(), 0, kUnit,
                                                "5a43dd85f6b147f4", 510, want_payload - 1ull,
                                                0x5a43dd85f6b147f4ull, 5ull, werr);
        dfold::Entry ne;
        (void) dfold::get_row(24570, ne);
        check(thin && dfold::entry_payload_bytes(ne) >= ne.row_bytes,
              "and the same slice over a row smaller than its own bit list weighs " +
                  std::to_string(dfold::entry_payload_bytes(ne)) + " bytes against " +
                  std::to_string(ne.row_bytes) + ", so neither ledger folds it: " + werr);
    }

    // four rows of one mixed ledger, each carrying its own tag's width -- and each answerable on its own, so
    // forgetting one of them cannot move the others
    dfold::Entry m0, m1, m2, m3;
    const bool three =
        dfold::get_row(24565, m0) && dfold::get_row(24566, m1) && dfold::get_row(24567, m2) && dfold::get_row(24569, m3);
    check(three && m0.kind == 1 && m1.kind == 1 && m2.kind == 0 && m3.kind == 2 && m0.chan != m1.chan &&
              m2.bits.empty() && !m3.bits.empty() && m3.chan < 0 && m3.basis < 0,
          "one ledger holds a sparse masked row, a dense one, a low-rank row and a plane at once, each with its own "
          "tag's numbers");
    check(dfold::forget_row(24566, 5ull), "the dense row can be handed back on its own generation");
    dfold::Entry still;
    check(dfold::get_row(24565, still) && still.usable && still.n_active > 0 && !dfold::get_row(24566, still),
          "and handing it back leaves the sparse row noted, neither widened nor moved");
    dfold::Entry kept;
    check(dfold::forget_row(24569, 5ull) && dfold::get_row(24567, kept) && kept.usable && kept.kind == 0 &&
              !dfold::get_row(24569, kept),
          "and a plane row is handed back the same way, leaving the low-rank row beside it standing");
}
// ------------------------------------------------------------------ 10. who sizes the ledger, and when
//
// The order a boot really takes is: seats filled, organs naturalized at the quiescent boundary, and only later a
// prompt pass that lets the tier run fold_setup() and plan().  The first two ask the fold ledger for row
// layer * NEXP + expert before the tier ever saw it, so the ledger has to be sized by whoever writes first.  The
// real boot found it empty and refused both rows (run/20261222-022247/s3aon/strata-tp.log:155-156), which is the
// state the first three checks below re-enact and the rest keep from ever coming back.
static void boot_order_check() {
    // This model, the way the engine is built: FNX_27B=0 gives NL 48 and NEXP 512 (model.hpp:43), so layer 47's
    // organ 500 is row 24564 and organ 503 is 24567 - the two rows the gate-c asset ledger names.
    constexpr int kNL = 48, kNEXP = 512;
    constexpr int kRowA = 47 * kNEXP + 500, kRowB = 47 * kNEXP + 503;
    check(kRowA == 24564 && kRowB == 24567, "the two rows a real boot tried to note are 24564 and 24567");

    Shape sh;
    sh.ffn = 64;
    sh.n_in = 64;
    std::string err;
    if (!sh.build({{0, 32}, {32, 64}}, err)) {
        check(false, "boot-order shape: " + err);
        return;
    }
    const long long chans = (long long) sh.geo.chans;
    std::vector<float> basis((std::size_t) 1 * (std::size_t) chans, 0.f);
    for (std::size_t i = 0; i < basis.size(); ++i) basis[i] = (float) ((int) (i % 5) - 2) * 0.01f;
    const int bi = dfold::add_basis(basis.data(), basis.size() * sizeof(float), 1, chans, "gatec-s2-rank1.bank128", err);
    check(bi >= 0, "a rank 1 basis is registered for the boot-order rows" + (err.empty() ? err : ": " + err));
    float coef[1] = {0.25f};
    const char* dig = "5a43dd85f6b147f4";

    // a). the state the old boot stood in: nothing sized yet, and the row the boundary asks for is refused by name.
    dfold::reset_rows(0);
    check(dfold::rows() == 0, "a ledger nobody has sized holds no rows at all");
    err.clear();
    check(!dfold::note_row(kRowA, 1, chans, sh.ffn, bi, coef, dig, 41, 1234, 0xa5ull, 3, err),
          "the first naturalize of such a boot is refused rather than written blind");
    check(err.find("outside a ledger of 0 rows") != std::string::npos,
          "and the refusal names the empty ledger the log showed" + (err.empty() ? err : ": " + err));

    // b). the writer sizes it: same figures, now accepted, and both rows read back whole.
    dfold::ensure_rows(kNL, kNEXP);
    check(dfold::rows() == kNL * kNEXP, "ensure_rows sizes a ledger for the model it was told about");
    err.clear();
    check(dfold::note_row(kRowA, 1, chans, sh.ffn, bi, coef, dig, 41, 1234, 0xa5ull, 3, err),
          "the row a boot naturalizes is noted once the ledger knows its model" + (err.empty() ? err : ": " + err));
    err.clear();
    check(dfold::note_row(kRowB, 1, chans, sh.ffn, bi, coef, dig, 42, 1234, 0xa6ull, 3, err),
          "and so is its neighbour" + (err.empty() ? err : ": " + err));
    dfold::Entry e;
    check(dfold::get_row(kRowA, e) && e.present && e.usable && e.rank == 1 && e.base_row == 41 &&
              std::strcmp(e.digest, dig) == 0,
          "the first row answers with its own coefficients, base row and digest");
    check(dfold::get_row(kRowB, e) && e.present && e.usable && e.base_row == 42 && e.base_crc == 0xa6ull,
          "and the second answers for itself, not with its neighbour's figures");

    // c). only a row outside the table is refused: the end of this model, and one past it.
    err.clear();
    check(dfold::note_row(kNL * kNEXP - 1, 1, chans, sh.ffn, bi, coef, dig, 43, 1234, 0xa7ull, 3, err),
          "the last row of the last layer is inside the ledger" + (err.empty() ? err : ": " + err));
    err.clear();
    check(!dfold::note_row(kNL * kNEXP, 1, chans, sh.ffn, bi, coef, dig, 44, 1234, 0xa8ull, 3, err),
          "one row past the end is refused, and the ledger is not grown to hide it");
    check(err.find("outside a ledger of " + std::to_string(kNL * kNEXP) + " rows") != std::string::npos,
          "with the size it was told named" + (err.empty() ? err : ": " + err));
    err.clear();
    check(!dfold::note_row(-1, 1, chans, sh.ffn, bi, coef, dig, 45, 1234, 0xa9ull, 3, err), "and a row nobody is"
          " on is refused the same way");

    // d). a second caller sizing the same n is a no-op, so the tier's fold_setup() cannot wipe what the boot noted;
    // a caller with no model to describe cannot shrink it either.
    dfold::ensure_rows(kNL, kNEXP);
    check(dfold::rows() == kNL * kNEXP, "sizing the same model twice changes nothing");
    check(dfold::get_row(kRowA, e) && e.present && e.usable, "and the notes a boot wrote survive it");
    dfold::ensure_rows(0, kNEXP);
    dfold::ensure_rows(-1, -1);
    check(dfold::rows() == kNL * kNEXP, "a caller with no layers to describe neither sizes nor empties the ledger");

    // e). a row in range that was never noted is "no delta", which is what a plan must hear for the other 24,574.
    check(!dfold::get_row(kRowA + 1, e), "a row inside the ledger but never noted answers no delta");
    check(!dfold::get_row(kNL * kNEXP - 2, e), "and so does one near the end nobody has written");
}

// ------------------------------------------------------------------ 1. the knobs, one process per spelling
//
// Every knob here is read once and lives for the life of the process, so a spelling that has to be seen cold needs a
// process of its own - the same shape l2_naturalize_test.cpp:1082 uses for FNX_L2_NAT_DELTA. The children below are
// forked before the parent has asked anything about the fold, so the answer each one gets is genuinely its first
// reading and not a latch the parent left behind.
struct KnobSet {
    const char* fold;   // nullptr is the knob not set at all
    const char* rank;
    const char* mib;
    bool expect_on;
    int expect_rank;
    long expect_mib;   // in MiB
};

// 13: what one pass may say about itself.  These figures used to be members of the prefill plan's state, which is
// how a run that streamed nothing got to print the 1100-token pass's numbers beside "0 streamed 0 MiB" three times
// (run/20261222-074007/s3bon:158-172).  The plan answers into a fresh bundle per pass now, so the reset is a
// construction and not a thing a caller can forget -- and the line a run reads is the line that pass earned.
static void pass_stats_check() {
    using fnx::l2::pf::FoldPass;
    using fnx::l2::pf::SwapPass;

    // The warm pass, as its line said it: nothing folded, everything whole, and the reason was no_entry.
    SwapPass warm;
    warm.carry_whole = 10310;
    warm.carry_travels = 21115ull << 20;
    warm.carry_plain = 21115ull << 20;
    warm.carry_no_line = 10310;
    FoldPass warm_fold;
    warm_fold.fold_whole = 10310;
    fnx::l2::pf::fold_tally(warm_fold, dfold::Why::NoEntry);
    warm_fold.fold_delta = 0;

    // The next request in that same process: 62 rows, 0 streamed. It asks a fresh bundle, and a fresh bundle says
    // zero -- which is the whole of the fix, and what a reader of the log needs to be able to trust.
    SwapPass quiet;
    check(quiet.carry_delta == 0 && quiet.carry_whole == 0, "a pass that streams nothing answers 0 delta / 0 whole");
    check(quiet.carry_travels == 0 && quiet.carry_plain == 0, "and 0 of 0 MiB, not the 21115 the pass before it moved");
    check(quiet.carry_no_line == 0 && quiet.carry_no_payload == 0 && quiet.carry_not_worth == 0 &&
              quiet.carry_unnamed == 0 && quiet.carry_not_held == 0 && quiet.carry_mismatch == 0,
          "and every swap refusal reason answers 0 rather than inheriting no_line 10310");

    FoldPass quiet_fold;
    bool tallies_clear = true;
    for (int k = 0; k < 16; ++k)
        if (quiet_fold.fold_why[k] != 0) tallies_clear = false;
    check(quiet_fold.fold_delta == 0 && quiet_fold.fold_whole == 0 && quiet_fold.fold_marked == 0 &&
              quiet_fold.fold_basis_up == 0 && quiet_fold.fold_base_bytes == 0 && tallies_clear,
          "a fresh FoldPass says 0 folded / 0 whole / 0 marked / 0 bases and no reason tallied");

    // ... and the bundles are values: the warm pass's line does not change because a later pass printed zeros.
    check(warm.carry_whole == 10310 && warm.carry_travels == (21115ull << 20) && warm_fold.fold_whole == 10310 &&
              warm_fold.fold_why[1] == 1,
          "and the pass that did stream keeps its own figures beside it, unread by the pass after it");

    // The three tag columns the fold line prints at its end ("N low-rank plus N masked and N bit-plane
    // differences"), which are three separate counters precisely so that a pass which folded only one of them says
    // so.  A fresh bundle answers 0 in all three; setting one leaves the other two at zero.
    check(quiet_fold.fold_lr == 0 && quiet_fold.fold_ch == 0 && quiet_fold.fold_pl == 0,
          "a fresh FoldPass answers 0 low-rank, 0 masked and 0 bit-plane, the way the fold line prints it");
    FoldPass only_planes;
    only_planes.fold_pl = 2;
    check(only_planes.fold_pl == 2 && only_planes.fold_lr == 0 && only_planes.fold_ch == 0,
          "and a pass that folded only planes keeps the other two columns at zero");

    // Where a refusal lands, because the log reads the slots by position (l2_pf.cu:1697-1710).
    FoldPass folded;
    folded.fold_delta = 3;
    const dfold::Why reasons[] = {dfold::Why::NoEntry, dfold::Why::NoMirror, dfold::Why::Digest, dfold::Why::Marked,
                                  dfold::Why::RankOver, dfold::Why::Overflows};
    for (const dfold::Why w : reasons) fnx::l2::pf::fold_tally(folded, w);
    fnx::l2::pf::fold_tally(folded, dfold::Why::NoEntry);   // twice, as 10310 rows did
    check(folded.fold_why[1] == 2 && folded.fold_why[8] == 1 && folded.fold_why[9] == 1 && folded.fold_why[11] == 1 &&
              folded.fold_why[3] == 1 && folded.fold_why[10] == 1,
          "each reason tallies into the slot the fold line prints it in");
    check(folded.fold_why[0] == 0, "and slot 0 stays empty: it is the switch-was-off slot, never a count");

    // A reason outside the dictionary is not a free write past the end of the array.
    fnx::l2::pf::fold_tally(folded, static_cast<dfold::Why>(static_cast<int>(dfold::Why::Count_) + 40));
    int inside = 0;
    for (int k = 0; k < 16; ++k) inside += folded.fold_why[k];
    check(inside == 7, "and a reason the dictionary does not have is refused, not written somewhere");

    // The pass line's shape, so a reader can tell "this pass streamed nothing" from "this pass streamed and folded
    // nothing": the two differ by the streamed count the same line carries, and by nothing else.
    check(quiet.carry_plain == quiet.carry_travels && quiet.carry_delta == 0,
          "a pass with nothing to move reports plain == travels at zero, which is a saving of zero and not a lie");
}

static int knob_child(const KnobSet& k) {
    if (k.fold) ::setenv("FNX_PF_DELTA_FOLD", k.fold, 1);
    else ::unsetenv("FNX_PF_DELTA_FOLD");
    if (k.rank) ::setenv("FNX_PF_DELTA_FOLD_RANK", k.rank, 1);
    else ::unsetenv("FNX_PF_DELTA_FOLD_RANK");
    if (k.mib) ::setenv("FNX_PF_DELTA_FOLD_MIB", k.mib, 1);
    else ::unsetenv("FNX_PF_DELTA_FOLD_MIB");
    // A ledger named in the environment is looked at only when the fold itself is on: with the switch off the tier
    // opens no file, sizes no row and says nothing, whatever else the environment carries.
    ::setenv("FNX_PF_DELTA_FOLD_SRC", "gatec-stream.foldsrc.txt", 1);

    const bool asked = dfold::on();
    const bool src_asked = dfold::src_on();
    const int cap_rank = dfold::rank_cap();
    const long cap_mib = (long) (dfold::mib_cap() / ((size_t) 1u << 20));

    // Whether a row can be noted at all is the switch's doing, not the caller's: off means the ledger stays shut even
    // for a row whose every figure is right, which is what keeps FNX_PF_DELTA_FOLD=0 from touching a byte.
    // The switch owns the ledger's size too: off, the caller that writes the first row still sizes nothing, so
    // FNX_PF_DELTA_FOLD=0 neither allocates nor reads a byte of it (delta_fold.hpp:464 ensure_rows).
    dfold::ensure_rows(48, 512);
    const bool sized = dfold::rows() == (k.expect_on ? 48 * 512 : 0);

    std::string err;
    std::vector<float> bv(64, 0.01f);
    float cf[1] = {0.5f};
    dfold::reset_rows(8);
    const int bi = dfold::add_basis(bv.data(), bv.size() * sizeof(float), 1, 64, "knob.bank128", err);
    const bool noted =
        dfold::note_row(3, 1, 64, 8, bi, cf, "5a43dd85f6b147f4", 0, 100, 7ull, 1, err);
    dfold::Entry e;
    const bool readable = dfold::get_row(3, e);

    // A pass that never asked for the fold has no row table, and the plan asks every row of the layer whether it
    // folds.  An empty answer has to mean "whole" and not a walk off the end, or the warm prompt dies at the first
    // request with FNX_PF_DELTA_FOLD=0 (run/20261222-013741: 6 of 6 runs, SIGSEGV).
    const std::vector<unsigned char> unsized;
    bool whole = true;
    for (size_t r = 0; r < 8u; ++r) whole = whole && dfold::row_folds(unsized, r) == 0;
    whole = whole && dfold::row_folds(unsized, 24576u) == 0 && dfold::row_folds(unsized, (size_t) -1) == 0;

    const bool right = asked == k.expect_on && src_asked == k.expect_on && cap_rank == k.expect_rank &&
                       cap_mib == k.expect_mib && noted == k.expect_on && readable == k.expect_on && whole && sized;
    if (!right) {
        std::fprintf(stderr,
                     "fold=%s rank=%s mib=%s answered on=%d rank=%d mib=%ld noted=%d sized=%d, wanted on=%d"
                     " rank=%d mib=%ld noted=%d\n",
                     k.fold ? k.fold : "(unset)", k.rank ? k.rank : "(unset)", k.mib ? k.mib : "(unset)", (int) asked,
                     cap_rank, cap_mib, (int) noted, (int) sized, (int) k.expect_on, k.expect_rank, k.expect_mib,
                     (int) k.expect_on);
        std::fflush(stderr);
    }
    return right ? 0 : 1;
}

static void knob_check() {
    static const KnobSet SETS[] = {
        {nullptr, nullptr, nullptr, false, 8, 128},   // nothing set: off, with the defaults ready
        {"0", nullptr, nullptr, false, 8, 128},
        {"", nullptr, nullptr, false, 8, 128},
        {"11", nullptr, nullptr, false, 8, 128},
        {"yes", nullptr, nullptr, false, 8, 128},
        {"true", nullptr, nullptr, false, 8, 128},
        {"1", "8", "128", true, 8, 128},
        {"1", "16", "4096", true, 8, 256},   // over both ceilings: clamped, not trusted
        {"1", "0", "-5", true, 1, 0},        // under both: rank 1 is the floor, 0 MiB disables folding
        {"1", "3", "64", true, 3, 64},       // a smaller rank cap is a smaller rank cap
    };
    std::string wrong;
    std::fflush(nullptr);
    for (const KnobSet& k : SETS) {
        const pid_t pid = ::fork();
        if (pid == 0) _exit(knob_child(k));
        int st = 0;
        const bool ok = pid > 0 && ::waitpid(pid, &st, 0) == pid && WIFEXITED(st) && WEXITSTATUS(st) == 0;
        if (!ok) wrong += wrong.empty() ? std::string("fold=") + (k.fold ? k.fold : "(unset)") +
                                              " rank=" + (k.rank ? k.rank : "(unset)") +
                                              " mib=" + (k.mib ? k.mib : "(unset)")
                                        : std::string(", ") + (k.fold ? k.fold : "(unset)") + "/" +
                                              (k.rank ? k.rank : "(unset)") + "/" + (k.mib ? k.mib : "(unset)");
    }
    check(wrong.empty(), "every spelling of the three knobs is read once, in a process of its own" +
                             (wrong.empty() ? std::string() : ": " + wrong));
}

// ------------------------------------------------------------------ 18. the decode window's door, at the moment it opens
//
// l2_dec.cu's open() is called at engine.cu:888, inside the per-card loop; the tier that owns the difference is
// wired later, by engine.cu:1107/1141 -> prefill.cu:1348 -> l2_pf.cu:865-872.  Asking the tier's own fold_armed()
// at that point (Step 8b-5) answered false for the life of the process, so the worker never opened its three
// tables and the fold never ran: the boot of 2026-12-29 printed `fired: 240` and `dec_fired: 0` in the same file
// (logs/tmp/s8b12_online/run.json).  Children, because FNX_PF_DELTA_FOLD is latched once per process.
struct DecArmSet {
    const char* fold;   // FNX_PF_DELTA_FOLD
    const char* swap;   // FNX_PF_DELTA_SWAP
    const char* dec;    // FNX_PF_DELTA_FOLD_DEC
    bool expect;
};

static int dec_arm_child(const DecArmSet& k) {
    if (k.fold) ::setenv("FNX_PF_DELTA_FOLD", k.fold, 1);
    else ::unsetenv("FNX_PF_DELTA_FOLD");
    if (k.swap) ::setenv("FNX_PF_DELTA_SWAP", k.swap, 1);
    else ::unsetenv("FNX_PF_DELTA_SWAP");
    if (k.dec) ::setenv("FNX_PF_DELTA_FOLD_DEC", k.dec, 1);
    else ::unsetenv("FNX_PF_DELTA_FOLD_DEC");
    // Nothing is wired: no fold_setup(), no plan, no row noted, no device in sight.  This is the expression
    // l2_dec.cu answers `g.fold_dec` with, kept here word for word, asked at engine.cu:888's moment.
    const bool armed = dfold::dec_window_armed(dfold::on(), evac::pf_delta_swap(),
                                               fnx::env_int("FNX_PF_DELTA_FOLD_DEC", 1) != 0);
    if (armed != k.expect) {
        std::fprintf(stderr, "dec arm: fold=%s swap=%s dec=%s armed %d, wanted %d%c",
                     k.fold ? k.fold : "(unset)", k.swap ? k.swap : "(unset)", k.dec ? k.dec : "(unset)",
                     (int) armed, (int) k.expect, 10);
        std::fflush(stderr);
        return 1;
    }
    return 0;
}

static void dec_arm_check() {
    static const DecArmSet SETS[] = {
        {nullptr, "1", nullptr, false},   // the master switch off: no window, whatever else the environment says
        {"1", nullptr, nullptr, false},   // nobody wrote a difference down: there is nothing to add
        {"1", "1", nullptr, true},        // the shape of logs/tmp/s8b12_online: armed, and the tier not wired yet
        {"1", "1", "0", false},           // FNX_PF_DELTA_FOLD_DEC=0 keeps the prompt-only shape it had until 8b-5
        {"0", "1", nullptr, false},       // exactly "1" means on, and "0" is not that
        {"1", "0", nullptr, false},       // ... and the same for the ledger beside it
    };
    std::string wrong;
    std::fflush(nullptr);
    for (const DecArmSet& k : SETS) {
        const pid_t pid = ::fork();
        if (pid == 0) _exit(dec_arm_child(k));
        int st = 0;
        const bool ok = pid > 0 && ::waitpid(pid, &st, 0) == pid && WIFEXITED(st) && WEXITSTATUS(st) == 0;
        if (!ok)
            wrong += wrong.empty()
                         ? std::string("fold=") + (k.fold ? k.fold : "(unset)") + " swap=" +
                               (k.swap ? k.swap : "(unset)") + " dec=" + (k.dec ? k.dec : "(unset)")
                         : std::string(", ") + (k.fold ? k.fold : "(unset)") + "/" +
                               (k.swap ? k.swap : "(unset)") + "/" + (k.dec ? k.dec : "(unset)");
    }
    check(wrong.empty(), "a decode window arms from its three knobs alone, at the moment it opens -- before the"
                             " tier has been wired, so init order cannot put the difference out of reach" +
                             (wrong.empty() ? std::string() : ": " + wrong));
}

int main() {
    // First thing, before this process has asked: a child forked after the parent asks would inherit the parent's
    // latch and answer the wrong thing with a straight face.
    knob_check();
    dec_arm_check();   // also before this process latches FNX_PF_DELTA_FOLD, for the same reason
    ::setenv("FNX_PF_DELTA_FOLD", "1", 1);
    ::setenv("FNX_PF_DELTA_FOLD_RANK", "8", 1);
    ::setenv("FNX_PF_DELTA_FOLD_MIB", "128", 1);

    // 1. the knobs are read once for the life of the process, so they are set before anything else is asked
    check(dfold::on() && dfold::rank_cap() == 8 && dfold::mib_cap() == 128u << 20, "the knobs say what they set");

    // 2. the channel map, on a shape that fits in a cache and on one as wide as the real model's rows
    {
        Shape sh;
        sh.ffn = 64;
        sh.n_in = 64;
        std::string err;
        if (sh.build({{0, 32}, {32, 64}}, err)) {
            cover(sh, "small");
            base_check(sh, "small");
            dec_window_check(sh, "small");
        } else
            check(false, "small shape: " + err);
    }
    {
        Shape sh;
        sh.ffn = 1024;
        sh.n_in = 1600;
        std::string err;
        if (sh.build({{0, 512}, {512, 1024}}, err)) {
            check(sh.geo.chans == 4915200u, "a row as wide as this model's: " + std::to_string(sh.geo.chans) +
                                                " channels");
            cover(sh, "wide");
            base_check(sh, "wide");
            dec_window_check(sh, "wide");
            // the three boundaries a seat can get wrong: end of gate, start of up, end of up, start of down
            DeltaBand g, d;
            std::string berr;
            if (dfold::band_gu(sh.geo, 0, g, berr) && dfold::band_dn(sh.geo, 0, d, berr)) {
                // Card 0 owns FF [0, 512) of the model's 1024, so its last gate channel is the one before card 1's
                // first - not the end of the model's whole gate block, which is a number the band never reaches.
                const long long n_in = (long long) sh.n_in, ffn = (long long) sh.ffn;
                const long long ff0 = (long long) sh.cards[0].ff0, ff1 = (long long) sh.cards[0].ff1;
                const long long gate_last = ff1 * n_in - 1;
                check(fnx::da_wide(g, 511, sh.n_in - 1) == gate_last, "the last gate element stops at this card's FF slice");
                DeltaBand g1;
                if (dfold::band_gu(sh.geo, 1, g1, berr))
                    check(fnx::da_wide(g1, 0, 0) == gate_last + 1,
                          "and the next card's first gate channel carries on where this one left off");
                check(fnx::da_wide(g, 512, 0) == ffn * n_in + ff0 * n_in,
                      "the first up element starts the up block, not the next gate row");
                check(fnx::da_wide(g, 1023, 0) == ffn * n_in + (ff1 - 1) * n_in,
                      "the last up row stays inside the up block");
                check(fnx::da_wide(d, 0, 0) == 2 * ffn * n_in + ff0, "and down begins where gate|up ends");
                check(fnx::da_wide(g, 1023, sh.n_in - 1) < (long long) sh.geo.chans,
                      "no band element runs past the end of the row");
            } else
                check(false, "wide bands: " + berr);
        } else
            check(false, "wide shape: " + err);
    }

    {
        // The shape this machine actually runs, said as a case of its own: FF 640 cut into two cards of 320
        // (`ff_slice=320` on both cards, logs/tmp/s8b12_online/strata-tp.log:93,98) over the model's 2560 answer
        // rows.  These are the exact figures dec_fold_apply() compares a window against -- the band's columns
        // against the caller's `x_stride`, its rows against its `out_stride` -- and a decode window hands both from
        // this card's own down descriptor (l2_dec.cu's fold_window), so the band and the GEMM have to name the same
        // 320 x 2560.  A band that names another card's slice adds one expert's difference into another's
        // activation, which is the failure this case exists to refuse.
        Shape sh;
        sh.ffn = 640;
        sh.n_in = 2560;
        std::string err;
        if (sh.build({{0, 320}, {320, 640}}, err)) {
            check(sh.geo.chans == 4915200u, "this model's own row: " + std::to_string(sh.geo.chans) + " channels");
            bool dn_exact = true, gu_exact = true;
            for (int t = 0; t < 2; ++t) {
                DeltaBand dn, gu;
                std::string berr;
                if (!dfold::band_dn(sh.geo, t, dn, berr)) {
                    dn_exact = false;
                    check(false, "machine down band on card " + std::to_string(t) + ": " + berr);
                } else if (dn.ncols != 320 || dn.rows_out != 2560 || dn.split_at != dn.rows_out)
                    dn_exact = false;
                if (!dfold::band_gu(sh.geo, t, gu, berr)) {
                    gu_exact = false;
                    check(false, "machine gate|up band on card " + std::to_string(t) + ": " + berr);
                } else if (gu.ncols != 2560 || gu.rows_out != 640 || gu.split_at != 320)
                    gu_exact = false;
            }
            check(dn_exact, "a decode window's down band is its card's 320 FF columns by the model's 2560 answer rows");
            check(gu_exact, "and its gate|up band is 2560 wide, this card's 320 gate rows then its 320 up rows");
            cover(sh, "machine");
            dec_window_check(sh, "machine");
        } else
            check(false, "machine shape: " + err);
    }

    // 4. half precision
    half_check();

    // 5. the addition, both bands, both cards, three ranks
    {
        Shape sh;
        sh.ffn = 64;
        sh.n_in = 64;
        std::string err;
        if (sh.build({{0, 32}, {32, 64}}, err)) {
            for (int which = 0; which < 2; ++which)
                for (int card = 0; card < 2; ++card)
                    for (int rank : {1, 4, 8}) {
                        add_check(sh, which, card, rank, "add gu/dn");
                    }
        } else
            check(false, "add shape: " + err);
    }
    {
        // the arithmetic across the boundaries, on the wide shape: rank 1, because a rank 8 basis over 4.9M
        // channels is 157 MB of test fixture for no extra guarantee
        Shape sh;
        sh.ffn = 1024;
        sh.n_in = 1600;
        std::string err;
        if (sh.build({{0, 512}, {512, 1024}}, err)) {
            add_check(sh, 0, 0, 1, "wide gu card 0");
            add_check(sh, 1, 1, 1, "wide dn card 1");
        } else
            check(false, "wide add shape: " + err);
    }

    // 5b. the masked half, both bands, both cards -- on the small shape, and on one as wide as this model's rows
    // with a mask as sparse as a real distilled correction (one channel in 64)
    {
        Shape sh;
        sh.ffn = 64;
        sh.n_in = 64;
        std::string err;
        if (sh.build({{0, 32}, {32, 64}}, err)) {
            chan_add_check(sh, 0, 0, 4, "chan gu card 0");
            chan_add_check(sh, 0, 1, 4, "chan gu card 1");
            chan_add_check(sh, 1, 0, 4, "chan dn card 0");
            chan_add_check(sh, 1, 1, 4, "chan dn card 1");
        } else
            check(false, "chan add shape: " + err);
    }
    {
        Shape sh;
        sh.ffn = 1024;
        sh.n_in = 1600;
        std::string err;
        if (sh.build({{0, 512}, {512, 1024}}, err)) {
            chan_add_check(sh, 0, 0, 64, "wide chan gu card 0");
            chan_add_check(sh, 1, 1, 64, "wide chan dn card 1");
        } else
            check(false, "wide chan add shape: " + err);
    }

    // 5c. the plane half, both bands, both cards -- small shape, and one as wide as this model's rows (a slice set
    // one channel in three, at a quantum small enough for a difference measured on weights to land inside a plane)
    {
        Shape sh;
        sh.ffn = 64;
        sh.n_in = 64;
        std::string err;
        if (sh.build({{0, 32}, {32, 64}}, err)) {
            plane_add_check(sh, 0, 0, 4, 0.0625f, "plane gu card 0");
            plane_add_check(sh, 0, 1, 4, 0.0625f, "plane gu card 1");
            plane_add_check(sh, 1, 0, 4, 0.0625f, "plane dn card 0");
            plane_add_check(sh, 1, 1, 4, 1.0f, "plane dn card 1");
        } else
            check(false, "plane add shape: " + err);
    }
    {
        Shape sh;
        sh.ffn = 1024;
        sh.n_in = 1600;
        std::string err;
        if (sh.build({{0, 512}, {512, 1024}}, err)) {
            plane_add_check(sh, 0, 0, 64, 9.5367431640625e-07f, "wide plane gu card 0");
            plane_add_check(sh, 1, 1, 64, 9.5367431640625e-07f, "wide plane dn card 1");
        } else
            check(false, "wide plane add shape: " + err);
    }

    // 6 and 7
    registry_check();

    // 8
    class_check();

    // 11 and 12: Step 3b-1's composition parity, and its ledger of streamed rows
    decode_parity_check();
    stream_ledger_check();

    // 5c and 15: how a masked row is refused, and what one ledger of both addable tags answers
    chan_pad_check();
    chan_refuse_check();
    plane_refuse_check();
    mixed_src_check();

    // 13: the per-pass figures, and 10: who sizes the ledger
    pass_stats_check();

    // 10
    boot_order_check();

    // 16: Step 8b-3's hand-back, last because it empties the ledger the sections above filled
    hot_swap_check();

    // 1, again: the latch is the first reading, not the last one. A run that decided half-way through which rows
    // it was adding to would be a run whose answers depend on when the environment happened to be read.
    ::setenv("FNX_PF_DELTA_FOLD", "0", 1);
    const bool still_on = dfold::on();
    ::setenv("FNX_PF_DELTA_FOLD", "1", 1);
    check(still_on && dfold::on(), "and turning the knob after the first answer changes nothing");

    std::printf("delta_fold_parity: %d checks, %d failures\n", checks, fails);
    return fails ? 1 : 0;
}
