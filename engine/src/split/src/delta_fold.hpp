// Step 3a's host half: what a prompt pass may add, and where in the row it belongs.
//
// Step 2b decided, once per organ, that a graduated expert is its base plus a difference, and it rebuilt the whole
// row on the host before seating it (src/delta_decode.hpp). Step 3a asks a cheaper question: a streamed expert does
// not need the composed row at all, because the GEMM can answer with the base and the difference can be added after
// it. For that to be more than a slogan, three things have to be answerable on the host, cheaply, before a byte is
// moved:
//
//   1. which channels this card's band really is, inside the row the delta was measured over  -> band_gu/band_dn
//   2. whether the bytes the tier already holds really are the base this delta names          -> wide_crc
//   3. whether adding this row's rank terms can produce a value a float can hold             -> note_row
//
// Everything here is host-only and CUDA-free, so the same answers come out of the engine and of a desk test
// (tools/delta_fold_parity_test.cpp), and the arithmetic those answers feed lives in src/delta_apply.hpp where both
// sides can read it. The tier's own state - which base is uploaded, which slot it lives at - stays in
// src/l2_pf.cu, where the device pointer is known; this header never pretends to own a card.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

#include "bank128.hpp"
#include "delta_apply.hpp"
#include "l2_naturalize.hpp"

namespace fnx {
namespace deltafold {

namespace nat = fnx::nat;   // l2_naturalize.hpp's geometry: the row, the cards, and where each card's slice is

// ------------------------------------------------------------------ the knobs (design 4), every one off by default
//
// Exactly "1" means on, like src/zero_boot.hpp and l2_naturalize.hpp:121 decide. The master switch is
// FNX_PF_DELTA_FOLD, and it is read once for the life of the process: a pass that started folding halfway through
// a run would be a pass whose slot layout differs from the one plan() sized.
inline bool knob_says(const char* v) { return v != nullptr && v[0] == '1' && v[1] == '\0'; }

inline bool on() {
    static const bool yes = knob_says(std::getenv("FNX_PF_DELTA_FOLD"));
    return yes;
}

// rank <= FNX_PF_DELTA_FOLD_RANK, clamped to 1..DA_RANK_MAX. The rank cap is a *safety* ceiling as much as a cost
// one: the tab that carries a row's coefficients is a fixed array of DA_RANK_MAX floats, and a kernel that had to
// read its rank from memory would be a kernel with one more dependent load per element.
inline int rank_cap() {
    static const int cap = [] {
        const char* v = std::getenv("FNX_PF_DELTA_FOLD_RANK");
        long long n = 8;
        if (v && v[0]) {
            try {
                n = std::atoll(v);
            } catch (...) {
                n = 8;
            }
        }
        if (n < 1) n = 1;
        if (n > DA_RANK_MAX) n = DA_RANK_MAX;
        return (int) n;
    }();
    return cap;
}

// how much of the tier a pass may keep for bases and basis vectors, in MiB. FNX_PF_DELTA_FOLD_MIB, clamped to
// 0..256: 0 disables folding without disabling the ledger, and the ceiling exists because this is memory the tier
// took from nobody - it comes out of the room FNX_L2_RESERVE_GIB kept away from the arena, and a prompt path that
// ate the arena is a prompt path that stopped a working server.  The number is the whole reservation: l2_pf.cu's
// fold_setup() splits it in two, one half for the bases and one half for the bank's vectors, so 128 means 64 + 64.
// At this model's row width (4,915,200 channels, delta_fold.hpp:142 band_geom) one rank term costs
// 4,915,200 * 4 = 18.75 MiB and one base costs 2 * 1.27 MiB for its two card slices, so 128 folds a handful of
// rows of one bank and nothing more - which is the point of 3a, and the figure a Gate C line reports against.
inline size_t mib_cap() {
    static const size_t cap = [] {
        const char* v = std::getenv("FNX_PF_DELTA_FOLD_MIB");
        long long n = 128;
        if (v && v[0]) {
            try {
                n = std::atoll(v);
            } catch (...) {
                n = 128;
            }
        }
        if (n < 0) n = 0;
        if (n > 256) n = 256;
        return (size_t) n;
    }();
    return cap * ((size_t) 1u << 20);
}

// ------------------------------------------------------------------ what a base is named by, and who may ask
//
// A base is named by the CRC-64/XZ of its bytes, and every bank writes that number as 16 hex characters:
// bank128.hpp:592 puts it into a manifest, and delta_decode.hpp:173 reads it back as the `base=` name a delta
// carries.  A fold that asked for 32 characters was asking for a name nothing in this tree writes, so both
// low-rank rows of a real bank were refused (run/20261222-013741/s3aon/strata-tp.log:154-155).  The 33-byte field
// below stays the evac book's width (l2_evac_book.hpp:293) so one name fits in either ledger; the length that is
// *accepted* is 16, which is also what stops a memcpy walking off a 17-byte string.
constexpr int DA_DIGEST_HEX = 16;

inline bool digest_hex_ok(const char* d) {
    if (!d || (int) std::strlen(d) != DA_DIGEST_HEX) return false;
    for (int i = 0; i < DA_DIGEST_HEX; ++i) {
        const char c = d[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

// Whether a row arrives as a base plus a difference.  fold_setup() is the only thing that sizes these tables, and
// with FNX_PF_DELTA_FOLD=0 it never ran - a plan that indexed the flags straight out of the vector walked NL * NEXP
// entries past the end of an empty one, and the warm prompt path died of it (l2_pf.cu:1556 / :1588).  An
// unsized table answers "this row travels whole", which is exactly what a pass with the switch off plans anyway.
inline unsigned char row_folds(const std::vector<unsigned char>& res, std::size_t row) {
    return row < res.size() ? res[row] : (unsigned char) 0;
}

// ------------------------------------------------------------------ why a row was not folded
//
// One enum for both halves: the content decisions live here (this delta is not a low-rank delta, its rank is over
// the cap, its base digest does not match the bytes the tier holds) and the tier decisions (no room, already
// uploaded, the mark it left). A plan that can name the reason is a plan an operator can fix; a counter that just
// says "whole" is not (design 4, and the same rule l2_evac_book.hpp:346 answers with).
enum class Why : unsigned char {
    Off = 0,        // FNX_PF_DELTA_FOLD=0: nothing was asked, and nothing was counted
    NoEntry,        // this row is not in the delta ledger at all: an ordinary expert, streaming as itself
    Tag,            // a delta, but not a LOWRANK_DELTA: the other two tags have no coefficients to add with
    RankOver,       // its rank is above FNX_PF_DELTA_FOLD_RANK
    NoBasis,        // the bank's basis vectors were not registered, so the terms have nothing to multiply
    BasisOverCap,   // ... or they are there, but this tier has no room left for them
    StoreOverCap,   // the base is known and its bytes are too big for the room that is left
    Width,          // this card's band is not the geometry the delta was measured over
    NoMirror,       // no page-locked copy of the base exists to check, so nothing can be proven about it
    Digest,         // the bytes that are there are not the base this delta was measured against
    Overflows,      // the terms could add to a value no float holds
    Marked,         // an earlier pass wrote a value that was not a number: this row streams whole now
    Count_
};

inline const char* name_of(Why w) {
    switch (w) {
        case Why::Off: return "off";
        case Why::NoEntry: return "no_entry";
        case Why::Tag: return "tag";
        case Why::RankOver: return "rank_over";
        case Why::NoBasis: return "no_basis";
        case Why::BasisOverCap: return "basis_over_cap";
        case Why::StoreOverCap: return "store_over_cap";
        case Why::Width: return "width";
        case Why::NoMirror: return "no_mirror";
        case Why::Digest: return "digest";
        case Why::Overflows: return "overflows";
        case Why::Marked: return "marked";
        default: return "unknown";
    }
}

// ------------------------------------------------------------------ where a band's elements are
//
// The two GEMMs of one expert on one card, stated as a DeltaBand (src/delta_apply.hpp:76-105). The numbers are read
// off a WideGeo - the same geometry l2_naturalize.hpp builds for a seat, from the same LayerW and CardW a decode
// window reads - and every field is checked against it rather than recomputed, so a card set that splits FF any
// other way is refused with the two figures named.
//
// A DeltaBand's x/out pointers are filled by the caller at launch: the band here is the part that is the same for
// every step of every pass, namely the channel map.
inline bool band_geom(const nat::WideGeo& g, int card, int which, DeltaBand& out, std::string& err) {
    out = DeltaBand{};
    const int n = (int) g.cards.size();
    if (g.bytes == 0 || n == 0) {
        err = "a band was asked for before its row geometry was agreed";
        return false;
    }
    if (card < 0 || card >= n) {
        err = "card " + std::to_string(card) + " was asked for a band of a row held by " + std::to_string(n) +
              " card(s)";
        return false;
    }
    const nat::CardGeo& c = g.cards[(size_t) card];
    const long long slice = (long long) c.ff1 - (long long) c.ff0;
    // The cards have to be given in the order their slices lie in the row: the CRC below and the channel map here
    // both walk the row once, and a card list in another order would describe a different row.
    long long at = 0;
    for (int k = 0; k < n; ++k) {
        const nat::CardGeo& d = g.cards[(size_t) k];
        if ((long long) d.ff0 != at) {
            err = "card " + std::to_string(k) + " holds FF rows [" + std::to_string(d.ff0) + ", " +
                  std::to_string(d.ff1) + ") while the cards before it end at " + std::to_string(at) +
                  ": a band walks the row in the order its cards hold it";
            return false;
        }
        at = (long long) d.ff1;
    }
    if (at != (long long) g.ffn) {
        err = "FF rows [0, " + std::to_string(g.ffn) + ") are not what the " + std::to_string(n) +
              " card(s) of this band add up to";
        return false;
    }
    if (slice <= 0 || g.gu_n_in == 0 || (g.chans % (std::size_t) (2 * g.ffn)) != 0) {
        err = "card " + std::to_string(card) + " has " + std::to_string(slice) + " FF rows of " +
              std::to_string(g.gu_n_in) + " values, for a row of " + std::to_string(g.chans) + " channels";
        return false;
    }

    if (which == 0) {
        // gate|up: 2*slice output rows, each a row of gu_n_in values. gate's rows are the first half of the row,
        // up's rows begin at gu_bytes/2 (l2_naturalize.hpp:106 `up_at = g.gu_bytes / 2`), and a card's slice of
        // either half starts at FF row ff0 (its :105 `gu_from`).
        out.rows_out = 2 * slice;
        out.split_at = slice;
        out.low_base = (long long) c.ff0 * (long long) g.gu_n_in;
        out.up_base = (long long) g.ffn * (long long) g.gu_n_in + out.low_base;
        out.row_stride_vals = (long long) g.gu_n_in;
        out.ncols = (long long) g.gu_n_in;
    } else {
        // down: dn_n_out output rows, each ffn values wide, and this card's slice of a row starts at channel ff0.
        // Its GEMM's input width is the slice, so the band's columns run [0, slice) and the map adds ff0 back.
        out.rows_out = (long long) g.dn_n_out;
        out.split_at = out.rows_out;   // never takes the up branch
        out.low_base = 2 * (long long) g.ffn * (long long) g.gu_n_in + (long long) c.ff0;
        out.up_base = 0;
        out.row_stride_vals = (long long) g.ffn;
        out.ncols = slice;
    }
    // The widest index either band can name has to be inside the row. This is the check that turns "the delta bank
    // was cut for another model" into a refusal instead of a read past the end of a basis vector.
    const long long last = (which == 0) ? (out.up_base + (out.rows_out - out.split_at - 1) * out.row_stride_vals +
                                           out.ncols - 1)
                                        : (out.low_base + (out.rows_out - 1) * out.row_stride_vals + out.ncols - 1);
    if (last < 0 || (unsigned long long) last >= g.chans) {
        err = std::to_string(last) + " is outside the row of " + std::to_string(g.chans) +
              " channels this band is standing in";
        return false;
    }
    return true;
}

inline bool band_gu(const nat::WideGeo& g, int card, DeltaBand& out, std::string& err) {
    return band_geom(g, card, 0, out, err);
}
inline bool band_dn(const nat::WideGeo& g, int card, DeltaBand& out, std::string& err) {
    return band_geom(g, card, 1, out, err);
}

// ------------------------------------------------------------------ the base's bytes, checked
//
// The tier is about to answer with bytes it already holds. Are they the base this delta was measured against? The
// bank says so: engine.cu:2284-2285 stores the base row's own check value (`brow->crc64`) beside the digest, and
// that value is a CRC-64/XZ of the row as the bank holds it - the wide row, gate rows then up rows then down rows,
// from seed 0 (bank128.hpp:147, and its chaining rule at :144-146).
//
// What the tier's page-locked copies hold is not the wide row; it is each card's seat (l2_naturalize.hpp:441
// gather_card). So the check is gather_card turned inside out: feed the CRC the same bytes in the same order,
// straight out of the mirrors, with no temporary for the whole row (2.6 MiB per row held on the host is exactly the
// bulk expansion this tree has been refusing since Step 2).
//
//   gu_seat[c] / dn_seat[c]  this card's page-locked halves, `gu_len` and `dn_len` bytes long
//
// A seat that is not exactly the slice the geometry describes - a stride with padding in it, a down half that is not
// whole 32-value blocks - answers false rather than skipping the bytes it does not understand: a check value that
// was only half checked is worse than one that was not taken.
inline bool wide_crc(const nat::WideGeo& g, const char* const* gu_seat, const char* const* dn_seat, std::size_t gu_len,
                     std::size_t dn_len, unsigned long long& crc, std::string& err) {
    crc = 0;
    const int n = (int) g.cards.size();
    if (g.bytes == 0 || n == 0) {
        err = "a base was checked before its row geometry was agreed";
        return false;
    }
    if (!gu_seat || !dn_seat) {
        err = "the page-locked copies a base is checked against were not given";
        return false;
    }
    std::size_t gate_up = 0, down = 0;
    for (int k = 0; k < n; ++k) {
        const nat::CardGeo& c = g.cards[(size_t) k];
        const std::size_t half = (std::size_t) (c.ff1 - c.ff0) * c.gu_row_bytes;
        const std::size_t rb_dn = ((std::size_t) (c.ff1 - c.ff0) / 32) * c.dn_type_bytes;
        if (!gu_seat[k] || !dn_seat[k]) {
            err = "card " + std::to_string(k) + " has no page-locked copy to check a base against";
            return false;
        }
        if (c.gu_stride != 2 * half || c.dn_stride != g.dn_n_out * rb_dn) {
            err = "card " + std::to_string(k) + " seats " + std::to_string(c.gu_stride) + " + " +
                  std::to_string(c.dn_stride) + " bytes and this row's slice is " + std::to_string(2 * half) +
                  " + " + std::to_string(g.dn_n_out * rb_dn) + ": a seat with padding in it cannot be checked by"
                  " walking it";
            return false;
        }
        if (gu_len < 2 * half || dn_len < g.dn_n_out * rb_dn) {
            err = "card " + std::to_string(k) + "'s copies are " + std::to_string(gu_len) + " + " +
                  std::to_string(dn_len) + " bytes and the slice needs " + std::to_string(2 * half) + " + " +
                  std::to_string(g.dn_n_out * rb_dn);
            return false;
        }
    }
    const unsigned char* const* gu = (const unsigned char* const*) gu_seat;
    const unsigned char* const* dn = (const unsigned char* const*) dn_seat;
    // gate rows, then up rows, in the order the cards hold them; then one row of down at a time.
    for (int k = 0; k < n; ++k) {
        const nat::CardGeo& c = g.cards[(size_t) k];
        const std::size_t half = (std::size_t) (c.ff1 - c.ff0) * c.gu_row_bytes;
        crc = bank128::crc64_xz(gu[k], half, crc);
        gate_up += half;
    }
    for (int k = 0; k < n; ++k) {
        const nat::CardGeo& c = g.cards[(size_t) k];
        const std::size_t half = (std::size_t) (c.ff1 - c.ff0) * c.gu_row_bytes;
        crc = bank128::crc64_xz(gu[k] + half, half, crc);   // up's rows, the second half of this card's copy
        gate_up += half;
    }
    for (std::size_t j = 0; j < g.dn_n_out; ++j) {
        for (int k = 0; k < n; ++k) {
            const nat::CardGeo& c = g.cards[(size_t) k];
            const std::size_t rb_dn = ((std::size_t) (c.ff1 - c.ff0) / 32) * c.dn_type_bytes;
            crc = bank128::crc64_xz(dn[k] + j * rb_dn, rb_dn, crc);
            down += rb_dn;
        }
    }
    (void) down;
    if (gate_up + down != g.bytes) {
        err = std::to_string(gate_up + down) + " bytes were walked for a row of " + std::to_string(g.bytes);
        return false;
    }
    return true;
}

// ------------------------------------------------------------------ what the ledger says a row is
//
// One entry per (layer * NEXP + expert), the same flattened row id l2_pf.cu plans on and l2_evac_book.hpp keeps.
// `why` names a refusal and is only worth reading when `usable` is false; a row that nothing refused answers
// Why::Off, because "no reason" and "the switch was off" are the same answer to a caller that is about to copy the
// row whole either way.
//
// A basis vector set is shared by every row of the bank that carried it - that is what low rank *means* - so it is
// registered once and rows point at it.
struct Basis {
    std::vector<float> v;       // rank * chans values, host, in the order the encoder laid them down
    long long chans = 0;
    int rank = 0;
    double absmax[DA_RANK_MAX] = {0, 0, 0, 0, 0, 0, 0, 0};   // per term: what one coefficient can reach
    const float* dev = nullptr;                              // the tier's copy, set by l2_pf when it uploads one
    std::string src;            // the bank it came from, for the one line that names a refusal
};

struct Entry {
    bool present = false;
    bool usable = false;
    int rank = 0;
    long long chans = 0;
    int ffn = 0;
    int basis = -1;
    // The four figures a held base has to answer to, exactly as l2_evac_book.hpp:291's BaseKey carries them: a
    // line written by the tier and a line written by a seat are the same line or the plan refuses the difference,
    // and it refuses it because two names for one base is one name too many.
    long long base_row = -1;
    unsigned long long row_bytes = 0;
    unsigned long long base_crc = 0;
    unsigned long long gen = 0;
    char digest[33] = {0};
    float coef[DA_RANK_MAX] = {0, 0, 0, 0, 0, 0, 0, 0};
    Why why = Why::Off;
};

// A lock, because two threads do ask: the graduation path that reads a bank (engine.cu's apply) and the prompt pass
// that plans around it run apart from each other. Nothing in here touches a card, so the lock is never held across
// a launch and cannot order a step.
struct State {
    std::mutex mu;
    std::deque<Basis> bases;   // a deque, so a reference handed out under the lock stays good while more are added
    std::vector<Entry> rows;
};

inline State& st() {
    static State s;
    return s;
}

// A basis vector set, from the bank's meta row. `bytes` has to be exactly rank * chans floats. The per-term maximum
// magnitude is folded here, once, because that is the number a row's safety check needs later and walking 1.6M
// floats per row is not something a plan can afford.
inline int add_basis(const float* v, std::size_t bytes, int rank, long long chans, const std::string& src,
                     std::string& err) {
    if (!on()) {
        err = "off";
        return -1;
    }
    if (!v || rank < 1 || rank > DA_RANK_MAX || chans <= 0) {
        err = "a basis of " + std::to_string(bytes) + " bytes was offered as " + std::to_string(rank) + " vectors of " +
              std::to_string(chans) + " values";
        return -1;
    }
    if (bytes != (std::size_t) rank * (std::size_t) chans * sizeof(float)) {
        err = std::to_string(bytes) + " bytes are not " + std::to_string(rank) + " vectors of " +
              std::to_string(chans) + " floats";
        return -1;
    }
    State& s = st();
    std::lock_guard<std::mutex> guard(s.mu);
    for (size_t k = 0; k < s.bases.size(); ++k)
        if (s.bases[k].src == src && s.bases[k].rank == rank && s.bases[k].chans == chans) return (int) k;
    Basis b;
    b.v.assign(v, v + (std::size_t) rank * (std::size_t) chans);
    b.rank = rank;
    b.chans = chans;
    b.src = src;
    for (int j = 0; j < rank; ++j) {
        double m = 0.0;
        const float* p = b.v.data() + (std::size_t) j * (std::size_t) chans;
        for (std::size_t c = 0; c < (std::size_t) chans; ++c) {
            const float f = p[c];
            if (!std::isfinite(f)) {
                err = src + " carries a basis value that is not a number at term " + std::to_string(j) + ", value " +
                      std::to_string(c);
                return -1;
            }
            const double a = std::fabs((double) f);
            if (a > m) m = a;
        }
        b.absmax[j] = m;
    }
    s.bases.push_back(std::move(b));
    return (int) s.bases.size() - 1;
}

inline const Basis* basis_at(int k) {
    State& s = st();
    std::lock_guard<std::mutex> guard(s.mu);
    return (k >= 0 && k < (int) s.bases.size()) ? &s.bases[(size_t) k] : nullptr;
}

inline void reset_rows(int n) {
    State& s = st();
    std::lock_guard<std::mutex> guard(s.mu);
    if (n <= 0) n = 0;
    if ((int) s.rows.size() != n) s.rows.assign((size_t) n, Entry{});
}

inline int rows() {
    State& s = st();
    std::lock_guard<std::mutex> guard(s.mu);
    return (int) s.rows.size();
}

// Size the ledger for a model of nl layers of nexp organs, and only while the switch is on.
//
// Who is allowed to ask this is the interesting part. The tier sizes it inside fold_setup(), next to the device
// mirrors of the same table; and the engine sizes it at the quiescent boundary, in front of the first note_row(),
// because a boot naturalizes its graduated organs before its first prompt pass has ever run plan().  Before that
// second caller existed, the first naturalize of a boot walked up to a ledger nobody had sized yet: the run
// log said so twice (run/20261222-022247/s3aon/strata-tp.log:155-156, "row 24564 is outside a ledger of 0
// rows") and the pass then streamed both rows whole with no_entry for every row of the layer.
//
// A caller that sizes to the same n is a no-op, so the two callers cannot wipe each other's notes; a switch that
// is off sizes nothing at all, which is what keeps FNX_PF_DELTA_FOLD=0 from allocating a byte it never reads.
// note_row() still refuses a row outside the table rather than growing it: a row number past the end is a model
// the caller described wrong, and growing here would hide that.
inline void ensure_rows(int nl, int nexp) {
    if (!on()) return;
    if (nl <= 0 || nexp <= 0) return;
    reset_rows(nl * nexp);
}

// One row's own half of a low-rank delta: its coefficients, and the four figures that say which base they belong to.
// Refused here, rather than at the copies: a row that could overflow is a row whose delta was cut for another base,
// and the operator wants to hear that before the pass runs.
//
// `digest_hex` is the 16 hex characters of the base's own CRC-64/XZ as the bank wrote them; `base_crc` is that same
// number as a value, which wide_crc() is asked to reproduce from the bytes the tier already holds.
inline bool note_row(int row, int rank, long long chans, int ffn, int basis_idx, const float* coef,
                     const char* digest_hex, long long base_row, unsigned long long row_bytes,
                     unsigned long long base_crc, unsigned long long gen, std::string& err) {
    if (!on()) {
        err = "FNX_PF_DELTA_FOLD is off";
        return false;
    }
    if (!coef || !digest_hex_ok(digest_hex)) {
        err = "a row was noted without its coefficients or without the 16 hex characters of a base digest";
        return false;
    }
    if (rank < 1 || rank > rank_cap()) {
        err = "rank " + std::to_string(rank) + " is above FNX_PF_DELTA_FOLD_RANK (" + std::to_string(rank_cap()) + ")";
        return false;
    }
    if (base_row < 0 || !row_bytes) {
        err = "a delta named a base row " + std::to_string(base_row) + " of " + std::to_string(row_bytes) +
              " bytes, and a base nobody can name is a base nothing can be added onto";
        return false;
    }
    if (chans <= 0 || ffn <= 0) {
        err = "a row of " + std::to_string(chans) + " channels at FF width " + std::to_string(ffn) + " was noted";
        return false;
    }
    State& s = st();
    std::lock_guard<std::mutex> guard(s.mu);
    if (row < 0 || row >= (int) s.rows.size()) {
        err = "row " + std::to_string(row) + " is outside a ledger of " + std::to_string(s.rows.size()) + " rows";
        return false;
    }
    if (basis_idx < 0 || basis_idx >= (int) s.bases.size()) {
        err = "basis " + std::to_string(basis_idx) + " was never registered for this row";
        return false;
    }
    const Basis& b = s.bases[(size_t) basis_idx];
    if (b.rank != rank || b.chans != chans) {
        err = "a row of rank " + std::to_string(rank) + " and " + std::to_string(chans) + " channels points at basis " +
              std::to_string(basis_idx) + ", which is rank " + std::to_string(b.rank) + " and " +
              std::to_string(b.chans) + " channels";
        return false;
    }
    Entry e;
    e.present = true;
    e.rank = rank;
    e.chans = chans;
    e.ffn = ffn;
    e.basis = basis_idx;
    e.base_row = base_row;
    e.row_bytes = row_bytes;
    e.base_crc = base_crc;
    e.gen = gen;
    e.why = Why::NoEntry;
    std::memcpy(e.digest, digest_hex, DA_DIGEST_HEX);
    e.digest[DA_DIGEST_HEX] = '\0';
    double reach = 0.0;
    for (int j = 0; j < rank; ++j) {
        if (!std::isfinite((double) coef[j])) {
            // Nothing is written for a refusal: every check above left the ledger alone, and a row that failed here
            // has to answer "no delta" for the same reason the plan would stream it whole. A half-written entry
            // would be a delta the tier folds with coefficients it never agreed to.
            err = std::string("coefficient ") + std::to_string(j) + " of this row is not a number";
            return false;
        }
        e.coef[j] = coef[j];
        reach += std::fabs((double) coef[j]) * b.absmax[j];
    }
    // One bound for the whole row: the largest difference any channel can reach. If that fits in a float with room
    // for the base's own answer, every channel does, and no per-channel walk is needed to promise it.
    if (!(reach < 1.0e30)) {
        err = "this row's terms could reach " + std::to_string(reach) + ", which a float cannot add onto a weight";
        return false;
    }
    e.usable = true;
    e.why = Why::Off;   // nothing about the row itself refused it; a plan may still stream it whole for a tier reason
    s.rows[(size_t) row] = e;
    return true;
}

inline bool get_row(int row, Entry& out) {
    State& s = st();
    std::lock_guard<std::mutex> guard(s.mu);
    if (row < 0 || row >= (int) s.rows.size()) return false;
    out = s.rows[(size_t) row];
    return out.present;
}

// A graduation handed back. The generation has to match, which is the same rule l2_evac_book.hpp:640 keeps: a newer
// lease wrote this line, so an older one's undo may not erase it.
inline bool forget_row(int row, unsigned long long gen) {
    State& s = st();
    std::lock_guard<std::mutex> guard(s.mu);
    if (row < 0 || row >= (int) s.rows.size()) return false;
    Entry& e = s.rows[(size_t) row];
    if (!e.present || e.gen > gen) return false;
    e = Entry{};
    return true;
}

// A plan's own mark: a row whose addition wrote a value that was not a number stops folding, permanently for the
// life of the process (a delta that overflowed once will overflow again). False when the row was not a delta, so a
// caller cannot mark an ordinary expert by accident.
inline bool mark_unusable(int row, Why why) {
    State& s = st();
    std::lock_guard<std::mutex> guard(s.mu);
    if (row < 0 || row >= (int) s.rows.size()) return false;
    Entry& e = s.rows[(size_t) row];
    if (!e.present) return false;
    e.usable = false;
    e.why = why;
    return true;
}

}  // namespace deltafold
}  // namespace fnx
