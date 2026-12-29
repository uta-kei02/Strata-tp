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
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

#include "bank128.hpp"
#include "delta_apply.hpp"
#include "delta_decode.hpp"   // Step 3b-2: the channel bit convention and how wide one difference row is, said once
#include "l2_naturalize.hpp"
// Step 4d: the catalog's difference shelf (src/l4_catalog.hpp), which is the same ledger a text fold list spells out
// by hand -- one row, its difference bank, and the base it adds itself onto -- read off the manifest instead.
#include "l4_catalog.hpp"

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

// Step 8b-3's second door: a seat the tier is *already holding* may fold too.
//
// fold_plan() has always asked for a row this pass streams, because the saving it was built for is that row's own
// bytes: the base lands once in the tier's store and the difference travels instead of them.  The desk run of
// 2026-12-29 found the gate shut on the one seat everybody was watching.  24/370 is hot, hot seats are what the
// arena keeps, and a 19 to 48 token prompt streams nothing at all -- the Step 3 run says so itself beside its 4-row
// and 62-row passes ("3060 experts to card 2 (3060 resident, 0 streamed",
// logs/tmp/gatec_step1/run/20261222-133005/s3bon/strata-tp.log:160,171).  That seat answered on the tier 1,104
// times in one window (logs/tmp/s8b3_online/run.json, tap window 1) while the tier added its difference 0 times.
//
// Exactly "1" admits a resident seat as well.  The arithmetic cannot tell the two apart: k_delta_apply adds onto
// whatever the GEMM above it wrote and reads no weight of its own (src/delta_apply.cu:14), and a resident row's
// bytes are standing on the device already -- so nothing lands, nothing gets skipped, and no byte moves.  The plan
// still refuses the row unless the arena's own copy folds to the digest the base bank wrote (l2_pf.cu's
// arena_base_holds), which is the same check the page-locked mirrors went through, against the bytes in use.
//
// Off -- anything but exactly "1" -- a streamed row is the only candidate, which is how every run until here behaved.
inline bool seat_free() {
    static const bool yes = knob_says(std::getenv("FNX_PF_DELTA_FOLD_SEAT"));
    return yes;
}

// The candidate question, cut loose from the tier's arrays so a CPU test can walk it: a row is a fold candidate when
// the tier runs it this pass (`taken`) and either it streams into a slot (`off >= 0`) or the seat door is open and it
// stands in the arena.  Off, this reads exactly `taken && off >= 0`, which is the line fold_plan() had.
inline bool row_is_candidate(bool seats, bool taken, long long off) { return taken && (off >= 0 || seats); }

// Step 8b-5b: the decode window's door, as three bools and nothing else.
//
// A decode window used to ask the tier whether it was folding, and at that moment the tier had not been wired yet.
// engine.cu:888 opens the decode worker inside the per-card loop, while the prompt path wires the tier later still
// (engine.cu:1107/1141 -> prefill.cu:1348 -> l2_pf.cu:865-872), so on the machine of 2026-12-29 that answer was
// false for the life of the process: the window's three tables were never opened, and a tier that added its
// difference 240 times over a prompt added it 0 times over the answer (logs/tmp/s8b12_online/run.json, and
// `fired` beside it).  So the window arms from the knobs -- the fold switch, the ledger that wrote the difference
// down, and FNX_PF_DELTA_FOLD_DEC -- and never from the tier's `fold_on`.  The per-round question stays where the
// device state is: l2_pf.hpp's dec_fold_wanted() reads fold_on and this layer's counts, so a tier that refused the
// fold, for want of room or of a ledger, costs a decode round one bool and no bytes beyond those three tables.
inline bool dec_window_armed(bool fold, bool swap, bool dec) { return fold && swap && dec; }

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
// entries past the end of an empty one, and the warm prompt path died of it (l2_pf.cu:1586 / :1618).  An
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
    // Step 3b-2: the difference is smaller than the row it replaces *never was*. An ACTIVE_CHAN_DELTA masks one
    // channel in seven and its payload (4,915,200/7 floats) is bigger than the 2.6 MiB of quantized bytes the row
    // already is, so folding it would ship more bytes than streaming it. fold_plan() refuses that here rather than
    // letting plan_swap() answer payload_not_smaller after the fact -- the two ledgers then disagree about the same
    // row in the same pass, which is exactly the mismatch this step is fixing.
    NotWorth,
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
        case Why::NotWorth: return "not_worth";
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
// bank says so: engine.cu:2297-2299 stores the base row's own check value (`brow->crc64`) beside the digest, and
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

// Step 3b-2: the same idea for a difference that names channels. The bank's meta row is a bit mask
// (src/delta_decode.hpp:139 delta_meta_bytes gives its width, :75 chan_get says which bit is which channel), and
// the mask is the same for every row of that bank -- so it is registered once, as a list of the channels it names,
// in the ascending order active_chan_compose_row walks them. A row then contributes the floats of its own payload
// row, beside that list (src/delta_apply.hpp DeltaChanTab), and nothing else.
//
// The bits past the row's width are padding and are ignored, exactly like delta_decode.hpp:436 chan_count ignores
// them: a delta cut for a narrower row than this model has still adds onto the channels it named, and a mask with a
// stray pad bit is not a delta that suddenly reaches into a channel it never mentioned.
struct Chan {
    std::vector<unsigned int> w;   // the masked channels, ascending, in the row's own channel space
    long long chans = 0;
    const unsigned int* dev = nullptr;   // the tier's copy of the list, set by l2_pf when it uploads one
    std::string src;
};

struct Entry {
    bool present = false;
    bool usable = false;
    int rank = 0;
    long long chans = 0;
    int ffn = 0;
    int basis = -1;
    // Which of the three addable tags this row is. 0 is a LOWRANK_DELTA, and the fields above answer for it; 1 is
    // an ACTIVE_CHAN_DELTA, and `chan` / `n_active` do; 2 is a BITPLANE_SLICE, and `bits` / `unit` / `plane_index`
    // do (Step 3b': the tag was only ever refused because a bit of an integer split has no value at an output, and
    // the index has one now -- docs/step3_delta_fold_design.md 13).
    unsigned char kind = 0;
    int chan = -1;             // kind 1: which registered mask this row's floats belong to
    long long n_active = 0;    // kind 1: how many channels that mask names, = the payload's float count
    // kind 1's own numbers. Unlike the basis vectors these belong to one row and to nobody else, so they live with
    // the row: l2_pf.cu uploads them into the tier's vector room the first time the row folds (l2_pf.cu's
    // fold_val_at / fold_val_gen remember which noting of the row that copy answers to). A low-rank row's floats are
    // its coefficients, above, and leaves this empty.
    std::vector<float> vals;
    // kind 2's own numbers: the plane's bits (one per wide channel of the row, the difference bank's own payload
    // row) and the value one set bit adds. The bits are the row's, like a masked row's floats are its own, so they
    // live with the row; the unit came out of the bank's index (delta_decode.hpp plane_unit_of_index) and is kept
    // here as a float so the tier's table has nothing to work out per pass.
    std::vector<unsigned char> bits;
    float unit = 0.f;
    int plane_index = -1;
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
    std::deque<Chan> masks;    // ... and the same rule for a bank's channel list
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

// A bank's channel mask, from its meta row. `bytes` has to be exactly the width that mask is cut at, because a
// shorter one would leave the channels at the end of the row unasked about and a longer one belongs to a wider
// model. Refused with the two figures, for the same reason add_basis() prints its two: an asset that names one
// width and carries another is an asset that was cut for a different seat.
inline int add_chan_mask(const unsigned char* mask, std::size_t bytes, long long chans, const std::string& src,
                         std::string& err) {
    if (!on()) {
        err = "off";
        return -1;
    }
    const std::size_t want = fnx::delta::delta_round8(((std::size_t) (chans > 0 ? chans : 0) + 7u) / 8u);
    if (!mask || chans <= 0 || bytes != want) {
        err = std::to_string(bytes) + " bytes of channel mask were offered for " + std::to_string(chans) +
              " channels, which are " + std::to_string(want) + " bytes of mask";
        return -1;
    }
    State& s = st();
    std::lock_guard<std::mutex> guard(s.mu);
    for (size_t k = 0; k < s.masks.size(); ++k)
        if (s.masks[k].src == src && s.masks[k].chans == chans) return (int) k;
    Chan c;
    c.chans = chans;
    c.src = src;
    c.w.reserve((size_t) chans / 8u + 1u);
    for (std::size_t k = 0; k < (std::size_t) chans; ++k)
        if (fnx::delta::chan_get(mask, k)) c.w.push_back((unsigned int) k);
    if (c.w.empty()) {
        err = src + " masks no channel of the " + std::to_string(chans) + " this row has: a difference that names"
                    " nothing adds itself onto nothing";
        return -1;
    }
    s.masks.push_back(std::move(c));
    return (int) s.masks.size() - 1;
}

inline const Chan* chan_at(int k) {
    State& s = st();
    std::lock_guard<std::mutex> guard(s.mu);
    return (k >= 0 && k < (int) s.masks.size()) ? &s.masks[(size_t) k] : nullptr;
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

// ------------------------------------------------------------------ handing the ledger back (Step 8b-3)
//
// FNX_PF_DELTA_FOLD_SRC used to be read exactly once per process (engine.cu's nat_fold_src_note, gated by
// NatState::fold_src_done), which made a distilled difference a restart: the bank file was ready at 20:31 and the
// engine that could use it had booted at 20:12. The operator's real ask - learn from what the table just answered,
// while the table keeps answering - needs the ledger read a second time, at a boundary the caller has proven quiet,
// for the same reason src/l4_reload.hpp swaps the seat table.
//
// This is the host half of that: give the ledger back, so the same code path that read it at load can read a newer
// one. Dropping the bases and the masks is not a detail - add_basis() hands back an *existing* index when a bank
// names a (src, rank, chans) triple it already registered, so a re-distilled bank written at the same path would
// otherwise keep pointing at yesterday's vectors, and the engine would fold a difference it never read. A cleared
// ledger registers the new numbers under a new index; the tier's copy of them is rewound beside it
// (l2_pf.cu's fold_reload_boundary, which owns the device pointers and never pretends this header does).
inline void clear_all() {
    State& s = st();
    std::lock_guard<std::mutex> guard(s.mu);
    s.rows.clear();
    s.bases.clear();
    s.masks.clear();
}

// What a ledger is worth, as one honest set of numbers. The last pair is the one an operator needs: a difference
// that was noted, armed and turned out to be all zeros is a door that opened onto a wall, and a count of seats
// cannot tell that from a difference that moves an answer.
struct Counts {
    int rows = 0;       // the table's size: NL * NEXP once somebody sized it, 0 before that
    int noted = 0;      // rows a difference is registered for
    int seats = 0;      // ... of those, the ones still usable: what a pass may add
    int nonzero = 0;    // ... of those, the ones whose difference actually carries a value
    int zero = 0;       // ... and the ones that carry none, whatever the tag says
    int bases = 0;      // basis vector sets registered (one per difference bank, shared by its rows)
    int masks = 0;      // channel masks registered (Step 3b-2)
};

// Does this row's difference carry a value? A low-rank row's answer is one of its coefficients, a masked row's is one
// of its channel floats, and a bit-plane row's is the unit one set bit adds. Asked per kind, because "all zeros"
// means a different thing for each of the three and nothing at all if they are pooled.
inline bool entry_carries_a_value(const Entry& e) {
    if (e.kind == 1) {
        for (size_t j = 0; j < e.vals.size(); ++j)
            if (e.vals[j] != 0.f) return true;
        return false;
    }
    if (e.kind == 2) return e.unit != 0.f;
    for (int j = 0; j < e.rank && j < DA_RANK_MAX; ++j)
        if (e.coef[j] != 0.f) return true;
    return false;
}

inline Counts counts() {
    State& s = st();
    std::lock_guard<std::mutex> guard(s.mu);
    Counts c;
    c.rows = (int) s.rows.size();
    c.bases = (int) s.bases.size();
    c.masks = (int) s.masks.size();
    for (size_t i = 0; i < s.rows.size(); ++i) {
        const Entry& e = s.rows[(size_t) i];
        if (!e.present) continue;
        ++c.noted;
        if (!e.usable) continue;
        ++c.seats;
        if (entry_carries_a_value(e)) ++c.nonzero;
        else ++c.zero;
    }
    return c;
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

// One row's own half of an ACTIVE_CHAN_DELTA: the floats of its payload row, beside the bank's channel list.
//
// `n_vals` has to be exactly how many channels that mask names -- the pairing is what the payload is, and a bank
// whose mask names 702,172 channels and whose row carries 702,171 floats is a bank whose rows were cut against a
// different mask. Nothing is written for a refusal, exactly as note_row() promises.
//
// The bound is the same promise in a different shape: |v| of every float finite, and the sum of them inside what a
// float can take added onto a weight. A masked row reaches at most the sum of its own floats, so unlike the low-rank
// case there is no coefficient to multiply the basis's largest value by -- the list itself is the reach.
inline bool note_chan_row(int row, long long chans, int ffn, int chan_idx, const float* vals, std::size_t n_vals,
                          const char* digest_hex, long long base_row, unsigned long long row_bytes,
                          unsigned long long base_crc, unsigned long long gen, std::string& err) {
    if (!on()) {
        err = "FNX_PF_DELTA_FOLD is off";
        return false;
    }
    if (!vals || !digest_hex_ok(digest_hex)) {
        err = "a row was noted without its masked values or without the 16 hex characters of a base digest";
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
    if (chan_idx < 0 || chan_idx >= (int) s.masks.size()) {
        err = "channel mask " + std::to_string(chan_idx) + " was never registered for this row";
        return false;
    }
    const Chan& c = s.masks[(size_t) chan_idx];
    if (c.chans != chans) {
        err = "a row of " + std::to_string(chans) + " channels points at mask " + std::to_string(chan_idx) +
              ", which was cut over " + std::to_string(c.chans);
        return false;
    }
    if ((std::size_t) c.w.size() != n_vals) {
        err = "the mask names " + std::to_string(c.w.size()) + " channels and this row carries " +
              std::to_string(n_vals) + " floats: a difference keeps the channels it was measured over";
        return false;
    }
    Entry e;
    e.present = true;
    e.kind = 1;
    e.chan = chan_idx;
    e.n_active = (long long) n_vals;
    e.chans = chans;
    e.ffn = ffn;
    e.rank = 0;
    e.basis = -1;
    e.base_row = base_row;
    e.row_bytes = row_bytes;
    e.base_crc = base_crc;
    e.gen = gen;
    e.why = Why::NoEntry;
    std::memcpy(e.digest, digest_hex, DA_DIGEST_HEX);
    e.digest[DA_DIGEST_HEX] = '\0';
    double reach = 0.0;
    for (std::size_t k = 0; k < n_vals; ++k) {
        if (!std::isfinite((double) vals[k])) {
            // Refused before the ledger is touched, for the same reason the low-rank path refuses a coefficient that
            // is not a number: the kernel would mark the row and stream it whole, and a row that was never worth
            // adding should not cost a pass to find that out.
            err = "masked value " + std::to_string(k) + " of this row, at channel " +
                  std::to_string(c.w[k]) + ", is not a number";
            return false;
        }
        reach += std::fabs((double) vals[k]);
    }
    if (!(reach < 1.0e30)) {
        err = "this row's masked values could reach " + std::to_string(reach) +
              ", which a float cannot add onto a weight";
        return false;
    }
    e.vals.assign(vals, vals + n_vals);   // the row carries its own numbers; nothing was written before this line
    e.usable = true;
    e.why = Why::Off;
    s.rows[(size_t) row] = e;
    return true;
}

// One row's own half of a BITPLANE_SLICE (Step 3b'): the plane's bits over this row's width, and the value one set
// bit adds.
//
// The width check is the one that keeps a plane honest: the bits are cut over the row's channels, so a bank whose
// payload is ceil(4,915,200/8) bytes and a seat of half that width are two different rows, and the fold would add
// one row's plane onto another row's answer. `unit` comes from the bank's index (delta_decode.hpp's
// plane_unit_of_index), which bank128.hpp's check() has already tied to the plane the index names -- a unit of 0, a
// unit that is not a number, and a plane number outside the 32 an integer has are all refused here rather than
// turned into an output nobody measured. Nothing is written for a refusal, as always.
//
// The reach is the same promise in its third shape: one set bit adds |unit|, at most `chans` of them are set, and a
// plane that could reach past what a float carries is a plane whose scale was chosen wrong.
inline bool note_plane_row(int row, long long chans, int ffn, const unsigned char* bits, std::size_t n_bits,
                           int plane_index, float unit, const char* digest_hex, long long base_row,
                           unsigned long long row_bytes, unsigned long long base_crc, unsigned long long gen,
                           std::string& err) {
    if (!on()) {
        err = "FNX_PF_DELTA_FOLD is off";
        return false;
    }
    if (!bits || !digest_hex_ok(digest_hex)) {
        err = "a row was noted without its plane bits or without the 16 hex characters of a base digest";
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
    if (plane_index < 0 || plane_index >= fnx::delta::DELTA_PLANES) {
        err = "plane " + std::to_string(plane_index) + " is outside the 0 to " +
              std::to_string(fnx::delta::DELTA_PLANES - 1) + " an integer split has";
        return false;
    }
    const std::size_t want = fnx::delta::delta_round8(((std::size_t) chans + 7u) / 8u);
    if (n_bits != want) {
        err = std::to_string(n_bits) + " bytes of plane bits were offered for " + std::to_string(chans) +
              " channels, which are " + std::to_string(want) + " bytes of bits: a plane cut for another width is"
              " another row's plane";
        return false;
    }
    if (!std::isfinite((double) unit) || unit == 0.f) {
        err = "this plane's unit is " + std::to_string((double) unit) +
              ", and a bit that adds nothing (or adds a number that is not a number) is not a difference";
        return false;
    }
    State& s = st();
    std::lock_guard<std::mutex> guard(s.mu);
    if (row < 0 || row >= (int) s.rows.size()) {
        err = "row " + std::to_string(row) + " is outside a ledger of " + std::to_string(s.rows.size()) + " rows";
        return false;
    }
    Entry e;
    e.present = true;
    e.kind = 2;
    e.chan = -1;
    e.n_active = 0;
    e.chans = chans;
    e.ffn = ffn;
    e.rank = 0;
    e.basis = -1;
    e.plane_index = plane_index;
    e.unit = unit;
    e.base_row = base_row;
    e.row_bytes = row_bytes;
    e.base_crc = base_crc;
    e.gen = gen;
    e.why = Why::NoEntry;
    std::memcpy(e.digest, digest_hex, DA_DIGEST_HEX);
    e.digest[DA_DIGEST_HEX] = '\0';
    // Every bit set is the worst this row can add, and it is a figure the scale alone answers -- so, as with the
    // other two tags, no per-channel walk is needed to promise the float can hold it.
    const double reach = std::fabs((double) unit) * (double) (unsigned long long) chans;
    if (!(reach < 1.0e30)) {
        err = "this plane's bits could reach " + std::to_string(reach) +
              ", which a float cannot add onto a weight: the plane was cut at too large a scale";
        return false;
    }
    e.bits.assign(bits, bits + n_bits);   // the row carries its own bits; nothing was written before this line
    e.usable = true;
    e.why = Why::Off;
    s.rows[(size_t) row] = e;
    return true;
}

// The bytes this row's difference carries in place of the row itself. Said here because both ledgers have to answer
// the same question with the same number: fold_plan() refuses a difference that is not smaller than the row it
// replaces (Why::NotWorth), and plan_swap() would refuse it again as payload_not_smaller -- two answers for one
// pass is the mismatch this step is fixing.
inline unsigned long long entry_payload_bytes(const Entry& e) {
    if (e.kind == 2)
        return fnx::delta::delta_row_bytes(bank128::TagBitplaneSlice, 0, (std::size_t) e.chans, 0);
    if (e.kind == 1)
        return fnx::delta::delta_row_bytes(bank128::TagActiveChanDelta, 0, (std::size_t) e.chans,
                                           (std::size_t) e.n_active);
    return fnx::delta::delta_row_bytes(bank128::TagLowrankDelta, e.rank, (std::size_t) e.chans, 0);
}

// Which difference tags a streamed row may be answered with at all, in this build. Said once here so the ledger's
// parse_src_line() and the engine's read-the-bank check cannot drift apart: 3b-1 admitted a LOWRANK_DELTA, 3b-2 an
// ACTIVE_CHAN_DELTA, and Step 3b' admits a BITPLANE_SLICE -- with one condition the tag itself cannot answer, which
// is why it is checked where the bank is opened rather than here. A plane's row is bits, and bits are only worth
// something at an output when the index carries the unit they add (src/bank128.hpp's delta record); an index written
// before 3b' carries neither scale nor unit, and such a bank keeps travelling whole, exactly as it did yesterday.
inline bool src_tag_ok(unsigned char tag) {
    return tag == bank128::TagLowrankDelta || tag == bank128::TagActiveChanDelta ||
           tag == bank128::TagBitplaneSlice;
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


// ------------------------------------------------------------------ rows that stream in two pieces (Step 3b-1)
//
// A graduation says "this organ, from now on, is its base plus a difference", and engine.cu writes the fold entry
// beside the seat it filled. A streamed row has no seat to be written beside: a prompt pass asks for it out of the
// tier, and the only party that knows the row is coming is an asset. FNX_PF_DELTA_FOLD_SRC names that asset - one
// line per row that may travel as a base plus a difference *without* anybody seating it in L1.
//
// The grammar is graduates.txt on purpose (l2_naturalize.hpp:139-150): the same key names, an unknown key refused
// the same way, a comment line led by '#'. What is not the same is what happens next. Nothing here picks a seat,
// copies a weight, or touches an L1 slot; the ledger only tells a plan which rows it may answer in two pieces, and
// fold_plan() (l2_pf.cu:1079) is still the party that decides, per pass, whether the bytes in front of it really are
// the base this difference was measured against.
//
// A pointer into the environment, held in a static the way l2_naturalize.hpp:525 holds one -- and it has to stay a
// pointer.  A function-local *std::string* here would be a static with a destructor, and registering that destructor
// takes its address; because the standard library declares basic_string as an extern template, the address is an
// undefined symbol, and the first archive on the link line that happens to define it is
// libstrata_kernels.a(router_top10.cu.o).  One std::string, three router kernels and one cubin later, the image this
// build ships had grown a TU it never launches (Gate B's added-symbol ledger caught it: ELF sm_75 34 -> 35).
inline const char* src_path() {
    static const char* p = std::getenv("FNX_PF_DELTA_FOLD_SRC");
    return p ? p : "";
}

// The ledger is only looked at with the fold on: FNX_PF_DELTA_FOLD=0 must not open a file, size a row, or say a
// word (design 4).
//
// Step 4d adds a second way for a fold ledger to exist: the difference shelf of the manifest FNX_L4_CATALOG names
// (src/l4_catalog.hpp). Either one turns this on -- a run that names no text file and opens only the catalog shelf
// still has rows to note -- and with FNX_PF_DELTA_FOLD=0 it stays off whatever else the environment says, so the
// default still opens nothing, sizes nothing and says nothing.
inline bool catalog_on() { return on() && l4cat::delta_armed(); }
inline bool src_on() { return on() && (src_path()[0] != '\0' || l4cat::delta_armed()); }

// One line of that ledger. `bank` is the difference, `base` is the row it adds itself onto, and both are refs a
// bank128 reader resolves the way graduates.txt's are resolved - an asset that names a moved file says so at the
// boundary rather than folding onto different bytes.
struct SrcRow {
    long long line = 0;
    int layer = -1;
    int expert = -1;
    long long row_id = -1;
    std::string bank;     // the delta bank: its rows are the coefficients, its meta row is the basis
    std::string base;     // the base bank the difference was measured over
    std::string quant;    // optional: the form the base row has to be in, compared and never interpreted
    std::string digest;   // optional: the 16 hex characters the base's own row table has to fold to
    std::string tag;      // LOWRANK_DELTA today; the other two names are refused with the step that folds them
};

// One line, refused with what it got wrong. The bounds (nl, nexp) come from the caller because a row number the
// model does not have is the one mistake a plan cannot recover from by itself: it would ask for a slot that was
// never sized (the failure run/20261222-022247 recorded as "row 24564 is outside a ledger of 0 rows").
inline bool parse_src_line(const std::string& text, long long ln, int nl, int nexp, SrcRow& out, std::string& err) {
    out = SrcRow{};
    out.line = ln;
    bool has_layer = false, has_expert = false, bad = false;
    const std::string at = "fold source line " + std::to_string(ln);
    size_t p = 0;
    while (p < text.size()) {
        while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == '\r')) ++p;
        if (p >= text.size()) break;
        size_t sp = text.find_first_of(" \t\r", p);
        const std::string kv = (sp == std::string::npos) ? text.substr(p) : text.substr(p, sp - p);
        p = (sp == std::string::npos) ? text.size() : sp + 1;
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) {
            err = at + " is not a key=value pair: " + kv;
            bad = true;
            break;
        }
        const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
        if (k == "layer") {
            out.layer = std::atoi(v.c_str());
            has_layer = true;
        } else if (k == "expert") {
            out.expert = std::atoi(v.c_str());
            has_expert = true;
        } else if (k == "row") {
            out.row_id = std::atoll(v.c_str());
        } else if (k == "bank") {
            out.bank = v;
        } else if (k == "base") {
            out.base = v;
        } else if (k == "quant") {
            out.quant = v;
        } else if (k == "digest") {
            out.digest = v;
        } else if (k == "tag") {
            if (!bank128::tag_known(bank128::tag_from_name(v))) {
                err = at + " names a format_tag " +
                      (bank128::tag_reserved_name(v) ? "the bank128 dictionary has only reserved a slot for: "
                                                     : "outside the bank128 dictionary: ") +
                      v;
                bad = true;
                break;
            }
            out.tag = v;
        } else {
            err = at + " names a key this engine does not know: " + k;
            bad = true;
            break;
        }
    }
    if (bad) return false;
    if (!has_layer || !has_expert) {
        err = at + " names no layer and expert";
        return false;
    }
    if (out.layer < 0 || out.layer >= nl || out.expert < 0 || out.expert >= nexp) {
        err = at + " is layer " + std::to_string(out.layer) + ", expert " + std::to_string(out.expert) +
              " of a " + std::to_string(nl) + " x " + std::to_string(nexp) + " model";
        return false;
    }
    if (out.row_id < 0) {
        err = at + " names a bank but no row of it";
        return false;
    }
    if (out.bank.empty()) {
        err = at + " names no bank=: the coefficients and the basis vectors live in a difference bank, not here";
        return false;
    }
    if (out.base.empty()) {
        err = at + " names no base=: a difference with no base named is a difference that cannot be checked against"
                   " the bytes a tier is already holding";
        return false;
    }
    if (out.digest.size() && !digest_hex_ok(out.digest.c_str())) {
        err = at + " gives digest=" + out.digest + ", which is not the 16 hex characters a base is named by";
        return false;
    }
    // All three difference tags are names this build can act on now (3b-1 low rank, 3b-2 masked channels, 3b' one
    // plane of an integer split). What is still refused is a tag that is not a difference at all: a whole-row tag
    // here would say "this row's payload is a row of the model", which is the one thing a fold entry must never
    // mean. Whether a *plane* line is foldable is answered one step later, where the bank is open and its index can
    // be asked for the unit its bits add (engine.cu's foldsrc note) -- a name in a ledger is not a unit.
    if (!bank128::delta_tag(bank128::tag_from_name(out.tag))) {
        err = at + " arrives as " + (out.tag.empty() ? "no format_tag" : out.tag) +
              ", and a streamed row is only ever answered in two pieces by a difference tag: LOWRANK_DELTA,"
              " ACTIVE_CHAN_DELTA or BITPLANE_SLICE";
        return false;
    }
    return true;
}

// The whole ledger. A line that is blank or led by '#' is not a row; every other line has to parse, because an
// asset with a typo in the middle of it is an asset that quietly stopped folding the rows behind the typo.
inline bool load_src(const std::string& path, int nl, int nexp, std::vector<SrcRow>& out, std::string& err) {
    out.clear();
    if (path.empty()) {
        err = "no fold source ledger was named";
        return false;
    }
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = path + ": no fold source ledger is there to read";
        return false;
    }
    std::string text;
    char buf[65536];
    size_t got = 0;
    while ((got = std::fread(buf, 1, sizeof(buf), f)) > 0) text.append(buf, got);
    std::fclose(f);
    long long ln = 0;
    size_t p = 0;
    while (p <= text.size()) {
        size_t nlpos = (p < text.size()) ? text.find('\n', p) : std::string::npos;
        const bool last = (nlpos == std::string::npos);
        std::string line = last ? text.substr(p) : text.substr(p, nlpos - p);
        p = last ? text.size() + 1 : nlpos + 1;
        ++ln;
        size_t q = 0;
        while (q < line.size() && (line[q] == ' ' || line[q] == '\t' || line[q] == '\r')) ++q;
        if (q >= line.size() || line[q] == '#') {
            if (last) break;
            continue;
        }
        SrcRow sr;
        if (!parse_src_line(line, ln, nl, nexp, sr, err)) {
            err = path + ": " + err;
            out.clear();
            return false;
        }
        out.push_back(std::move(sr));
        if (last) break;
    }
    return true;
}

// ------------------------------------------------------------------ the same ledger off the catalog (Step 4d)
//
// What every count below means, and why the refusals are counted instead of merely skipped: a shelf that answers
// "no rows" for three different reasons has to say which one, or an operator reads an empty fold the way they read
// a model with no differences.
struct CatalogCounts {
    int rows = 0;        // rows handed back as foldable: the shelf says these may stream in two pieces
    int lowrank = 0, chan = 0, plane = 0;   // ... by which of the three kernels the difference comes back
    int no_base = 0;     // nothing whole-row answers that number: no base bank, so no digest can ever be bound
    int route = 0;       // 3.3: a platter shut the prompt batch on this difference, and no promise opens it
    int absent = 0;      // its payload is not there at the size the ledger recorded
    int no_tag = 0;      // an index tag this build cannot add back (the dictionary has reserved slots it cannot)
    int priced = 0;      // the payload is no smaller than the whole row: fold_plan() declines it (Why::NotWorth)
};

// The fold ledger the manifest writes, in the same SrcRow shape the text ledger produces -- which is the point: the
// engine's note below does not change, so a catalog row meets exactly the checks a hand-written row meets (the tag
// must be a difference, the base bank must hold that row at this model's width, and the base's own row table has to
// fold to the digest the difference was learned on).
//
// Two refusals are made here rather than on a pass, because both are facts about the ledger and not about the bytes
// in front of the tier: a difference on the archive is out of reach of a prompt batch (tier_catalog.hpp:121), and a
// difference with no whole-row bank under it has nothing to be checked against. Everything else -- width, digest,
// a NaN in the plan -- stays where it has always been decided, fail-closed, one row at a time.
inline bool load_src_from_catalog(const l4cat::Ledger& L, int nl, int nexp, std::vector<SrcRow>& out,
                                  CatalogCounts& c) {
    out.clear();
    if (nl <= 0 || nexp <= 0) return false;
    const long long n = (long long) nl * (long long) nexp;
    for (long long g = 0; g < n; ++g) {
        const l4cat::DeltaAnswer* d = L.delta_answer(g);
        if (!d) continue;
        if (!d->present) { ++c.absent; continue; }
        if (!src_tag_ok(d->tag)) { ++c.no_tag; continue; }
        std::string re;
        if (!L.delta_route_ok(g, (unsigned char) fnx::tier::RoutePrefillBatch, re)) { ++c.route; continue; }
        const l4cat::Answer* under = L.answer(g);
        const l4cat::DeltaAnswer held = *d;   // the asset_of() overloads want a stable object
        const tier::Asset* rec = L.asset_of(held);
        const tier::Asset* base_rec = (under && under->bank) ? L.asset_of(*under) : nullptr;
        if (!rec || !base_rec) { ++c.no_base; continue; }
        SrcRow sr;
        sr.line = (long long) out.size() + 1;   // a shelf position, said as a line so one message says one shape
        sr.layer = (int) (g / nexp);
        sr.expert = (int) (g % nexp);
        sr.row_id = held.row_id;
        sr.bank = rec->path_knob;
        sr.base = base_rec->path_knob;
        sr.tag = bank128::tag_name(held.tag);
        sr.digest = held.digest;   // empty only for an index that had none: the note then binds on the bank itself
        out.push_back(std::move(sr));
        ++c.rows;
        if (held.tag == bank128::TagLowrankDelta) ++c.lowrank;
        else if (held.tag == bank128::TagActiveChanDelta) ++c.chan;
        else if (held.tag == bank128::TagBitplaneSlice) ++c.plane;
        // The load-time price: a difference whose payload is no smaller than the row it replaces is not worth
        // folding, and fold_plan() declines it on the pass (l2_pf.cu's Why::NotWorth column). Counted here so a Gate
        // C can predict the column, never to *replace* it -- the pass still decides with the real seat widths.
        if (under->bytes != 0 && held.bytes >= under->bytes) ++c.priced;
    }
    return !out.empty();
}

}  // namespace deltafold
}  // namespace fnx
