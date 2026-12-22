//  Step 2's half of a delta bank: what its bytes mean, and one row of them put back.
//
//  src/bank128.hpp writes a bank and reads it back, and it refuses a delta row on purpose (bank128.hpp:1316): a
//  low-rank coefficient vector is not a row of the model, and handing it back as if it were one seats wrong weights
//  under a running graph -- the silent kind, the expensive kind.  What decodes it lives here: host-only, no CUDA
//  anywhere, and deliberately free of ggml.  The row's formats are named, and the caller hands over the two
//  functions that answer those names.  That is what lets the engine rebuild a graduation out of the same quantized
//  rows it seats everywhere else, while a unit test answers the same header with a float identity and costs nobody
//  a link to ggml (src/bank128_delta_test.cpp is built by the plain-C++ foreach in CMakeLists.txt:230-246).
//
//  The three tags, and the one rule they share (docs/step2_delta_naturalize_design.md 1.4 and 3.2):
//
//    LOWRANK_DELTA      the difference is rank numbers a row: the coefficients of the bank's own basis vectors, and
//                       the bank keeps those vectors in one meta row above every row a model can name.
//                       diff[c] = sum over j of coef[j] * basis[j][c].
//    ACTIVE_CHAN_DELTA  the difference touches some channels only: the mask sits in the meta row and the row carries
//                       one float per masked channel, in ascending channel order.
//    BITPLANE_SLICE     one plane of an integer split of the difference: bit c of plane delta.plane_index, channel
//                       c.  A plane is added in its own unit -- 2^plane, and -2^31 for plane 31, the sign bit of the
//                       two's-complement integer -- which is what makes all 32 planes together the difference and a
//                       plane alone a fraction of a story.  This is 2b's convention, and it is the encoder's: the
//                      encoder sets bit c from nearbyint(diff[c]) (bank_split.hpp:2352-2365), so a slice decoded
//                       alone adds that plane's worth, and the 32 slices of one value sum to the value.
//
//  All three are added, never replaced, and all three are added in float.  A difference that has already been
//  rounded twice cannot be added onto a quantized row and expected to mean anything, so a row is decoded to float,
//  the difference added, and the sum quantized once into the format the seat actually holds.  A delta whose used
//  bytes are all zero short-circuits that: the answer is the base's own bytes, copied, and it is bit for bit the
//  base rather than a round trip that happens to look the same.
//
//  One row at a time, and the largest thing that exists here is one row.  A distillation's own 22-to-25-bank spread
//  is what filled a 56 GiB cgroup and put the embedding table into swap (Gate C's i_zb1 and j_zb1), so this header
//  never holds more than one row, one bank's meta row, and the difference of one row: the caller reads a base row,
//  decodes it, hands it over and drops it before the next one is asked for.
//
//  Like the headers it stands on, every answer is bool plus a one-line err the caller can print, and a false return
//  leaves dst alone.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "bank128.hpp"

namespace fnx::delta {

namespace book = fnx::bank128;

// The band a delta bank's own record of itself lives in.  A bank's rows ascend (bank128.hpp:771-786) and a delta is
// cut over the rows a model can name, so the meta row -- the basis vectors, or the channel mask -- takes an id above
// every one of them rather than one that could collide with an expert.  bank_split.hpp's BaseRef::check refuses a
// base that reaches the band, so the two rules are the same rule seen from either side.
//
// The five figures, the three compositions, the channel bit convention and the digest fold live here and nowhere
// else: an encoder and a decoder that each wrote down the same arithmetic twice is how a graduation ends up seated
// with weights that mean something to only one of them.
inline constexpr long long DELTA_META_ROW_ID0 = 1000000000LL;
inline constexpr int DELTA_RANK_MAX = 64;
inline constexpr int DELTA_PLANES = 32;
inline constexpr std::size_t DELTA_ALIGN = 8;

// One bank's worth of delta resident on the host, and one bank's worth of composed rows on their way to a card.
// The discipline (design 0.2) is that a synthesis is one row at a time: 22 to 25 banks spread out at once is what
// fills a 56 GiB cgroup and puts the anonymous pages into swap, and a tool that swaps is a tool nobody can run next
// to a serving engine.  A plan that would need more than this is refused rather than allowed to thrash.
inline constexpr unsigned long long DELTA_BLOCK_BYTES_MAX = 1ull << 30;

// The channel bit convention, shared by the active-channel mask and by a bitplane slice: channel c lives in byte
// c/8 at bit c%8.  One reader answers both, and a byte order invented twice is a byte order that drifts.
inline std::size_t delta_round8(std::size_t n) { return (n + (DELTA_ALIGN - 1)) & ~(DELTA_ALIGN - 1); }
inline bool chan_get(const unsigned char* mask, std::size_t c) { return ((mask[c >> 3] >> (c & 7)) & 1u) != 0; }
inline void chan_put(unsigned char* mask, std::size_t c) {
    mask[c >> 3] = (unsigned char) (mask[c >> 3] | (1u << (c & 7)));
}
inline std::size_t chan_count(const unsigned char* mask, std::size_t chans) {
    std::size_t n = 0;
    for (std::size_t c = 0; c < chans; ++c)
        if (chan_get(mask, c)) ++n;
    return n;
}

// The value one set bit of a bank's plane adds, in the units the row's own weights are in.
//
// An index written before Step 3b' names neither scale nor unit, and the answer for such a bank is the convention
// 2b's encoder cut to: nearbyint() of the difference, so one unit is one weight unit and plane p is worth 2^p
// (plane 31 being the sign, -2^31). That is byte for byte what those banks have always decoded to.
//
// An index that does carry them (bank_split.hpp's encode-delta writes both, and bank128.hpp's check() has already
// made sure the unit is the scale times this very plane) answers with the recorded unit -- which is the whole point
// of 3b': a difference measured on weights of order 1e-2 rounds to zero at a unit of 1, so a plane cut at unit 1
// carries no information about such a row, and a fold that adds it onto an output adds a number the asset never
// meant. A text that will not parse or that is not finite is refused rather than read as 1; a plane whose unit has
// to be guessed is a weight that has to be guessed.
inline bool plane_unit_of_index(const book::Idx& ix, float& unit, std::string& err) {
    const long long plane = ix.delta.plane_index;
    if (ix.delta.unit.empty()) {
        if (plane < 0 || plane >= DELTA_PLANES) {
            err = "a " + ix.model_id + " plane " + std::to_string(plane) +
                  " names neither a scale nor a unit, and it is not one of the planes an integer split has";
            return false;
        }
        unit = (plane == 31) ? -2147483648.0f : (float) (1u << (unsigned) plane);
        return true;
    }
    if (!book::float_of_canonical_text(ix.delta.unit, unit, "the plane's unit", err)) return false;
    if (unit == 0.f) {
        err = ix.model_id + " names a plane whose set bit adds nothing: a slice of nothing is seated as nothing";
        return false;
    }
    return true;
}

// The three compositions, one row at a time, in double.  The card-side composer of a later step is written against
// these: the math that decides whether a graduation helped is said once, on the host, where a test can read it.
inline void lowrank_compose_row(const float* coef, const float* basis, int rank, std::size_t chans, float* out) {
    for (std::size_t c = 0; c < chans; ++c) out[c] = 0.0f;
    for (int j = 0; j < rank; ++j) {
        const double w = (double) coef[j];
        if (w == 0.0) continue;
        const float* v = basis + (std::size_t) j * chans;
        for (std::size_t c = 0; c < chans; ++c) out[c] = (float) ((double) out[c] + w * (double) v[c]);
    }
}

inline void active_chan_compose_row(const float* packed, const unsigned char* mask, std::size_t chans, float* out) {
    std::size_t at = 0;
    for (std::size_t c = 0; c < chans; ++c) out[c] = chan_get(mask, c) ? packed[at++] : 0.0f;
}

// One plane of a 32-plane integer split, applied onto an accumulator.  Plane 31 is the sign bit of the two's
// complement integer; the full value is all 32 planes together, which is why a slice names the plane it is.
// What this header's *value* convention is -- how much one set bit is worth -- is answered by plane_unit_of_index()
// below, not here: this function moves bits, and the number a bit stands for lives in the bank's index.
inline void bitplane_apply_row(const unsigned char* bits, int plane, std::size_t chans, unsigned int* acc) {
    const unsigned int keep = ~(1u << (unsigned int) plane);
    for (std::size_t c = 0; c < chans; ++c) {
        const unsigned int b = (unsigned int) ((bits[c >> 3] >> (c & 7)) & 1u);
        acc[c] = (acc[c] & keep) | (b << (unsigned int) plane);
    }
}

// The digest fold.  Little-endian eight bytes per number, so the same figures fold to the same answer whichever
// machine cut them, and the running seed is the same CRC-64 the banks and the ledgers are folded with.
inline unsigned long long fold_num(unsigned long long seed, unsigned long long v) {
    unsigned char b[8];
    for (int k = 0; k < 8; ++k) b[k] = (unsigned char) ((v >> (8 * k)) & 0xFFull);
    return book::crc64_xz(b, sizeof(b), seed);
}
inline unsigned long long fold_text(unsigned long long seed, const std::string& s) {
    return book::crc64_xz(s.data(), s.size(), seed);
}

// How wide one row of a delta is, and what its bank has to say about itself besides its rows.  A BITPLANE_SLICE
// needs no meta row, because its plane number is already a field of the index, and an empty meta row would take a
// seat and answer nothing (bank128.hpp:781 refuses a row of no bytes).
inline std::size_t delta_row_bytes(unsigned char tag, int rank, std::size_t chans, std::size_t active) {
    switch (tag) {
        case book::TagLowrankDelta: return delta_round8((std::size_t) rank * 4u);
        case book::TagActiveChanDelta: return delta_round8(active * 4u);
        case book::TagBitplaneSlice: return delta_round8((chans + 7u) / 8u);
        default: return 0;
    }
}

inline std::size_t delta_meta_bytes(unsigned char tag, int rank, std::size_t chans) {
    switch (tag) {
        case book::TagLowrankDelta: return delta_round8((std::size_t) rank * chans * 4u);
        case book::TagActiveChanDelta: return delta_round8((chans + 7u) / 8u);
        default: return 0;
    }
}

// ------------------------------------------------------------------ the fold a base's identity is made of
//
// A delta names its base by digest: the path it was named by, the byte range, the row count and one check value per
// base row.  bank_split.hpp's base_digest() folds those two ways -- from a flat range it reads once, or out of a
// banked base's own index -- and the engine has to fold the same answer out of the base bank it has in front of it,
// with no plan.json in sight.  Three calls say the fold once, so the encoder's answer and the decoder's answer
// cannot drift by a field somebody added to one list and not the other.
inline unsigned long long base_fold_head(const std::string& path_knob, unsigned long long payload_off,
                                         unsigned long long row_bytes, long long first_row,
                                         unsigned long long count) {
    unsigned long long seed = fold_text(0, "strata-bank128-base-v1");
    seed = fold_text(seed, path_knob);
    seed = fold_num(seed, payload_off);
    seed = fold_num(seed, row_bytes);
    seed = fold_num(seed, (unsigned long long) first_row);
    seed = fold_num(seed, count);
    return seed;
}

inline unsigned long long base_fold_row(unsigned long long seed, long long row_id, unsigned long long bytes,
                                        unsigned long long crc64) {
    seed = fold_num(seed, (unsigned long long) row_id);
    seed = fold_num(seed, bytes);
    seed = fold_num(seed, crc64);
    return seed;
}

inline std::string base_fold_hex(unsigned long long seed) {
    char hex[24];
    std::snprintf(hex, sizeof(hex), "%016llx", seed);
    return std::string(hex);
}

// The digest of a banked base, folded straight out of that bank's row table.  A bank's rows ascend and a bank of a
// model carries one meta row only when it is itself a delta, so the model's rows are the rows below the meta band --
// and a base that is itself a delta answers here with its own refusal, because a delta onto a delta is a chain the
// ledger has no field for and no test for either.
inline bool base_digest_of_index(const book::Idx& ix, const std::string& ref_name, std::string& hex_out,
                                 std::string& err) {
    hex_out.clear();
    err.clear();
    if (ix.rows.empty()) {
        err = ref_name + ": a base bank with no rows adds itself onto nothing";
        return false;
    }
    if (book::delta_tag(ix.tag)) {
        err = ref_name + " is a " + std::string(book::tag_name(ix.tag)) +
              " bank, and a delta cannot add itself onto a delta: the base has to be whole rows";
        return false;
    }
    std::size_t n = 0;
    for (const book::Row& r : ix.rows)
        if (r.row_id < DELTA_META_ROW_ID0) ++n;
    if (n != ix.rows.size()) {
        err = ref_name + " holds " + std::to_string(ix.rows.size() - n) +
              " row(s) at or above the meta band, and the base of a delta is a bank's whole row table";
        return false;
    }
    if (ix.rows[0].bytes == 0) {
        err = ref_name + " row " + std::to_string(ix.rows[0].row_id) + " is recorded as 0 bytes";
        return false;
    }
    unsigned long long seed = base_fold_head(ref_name, ix.source.payload_off, ix.rows[0].bytes, ix.rows[0].row_id,
                                             (unsigned long long) ix.rows.size());
    for (std::size_t k = 0; k < ix.rows.size(); ++k) {
        const long long want = ix.rows[0].row_id + (long long) k;
        if (ix.rows[k].row_id != want) {
            err = ref_name + " holds row " + std::to_string(ix.rows[k].row_id) + " where base row " +
                  std::to_string(want) + " was expected: a base's rows are one unbroken run";
            return false;
        }
        if (ix.rows[k].bytes != ix.rows[0].bytes) {
            err = ref_name + " holds row " + std::to_string(want) + " as " + std::to_string(ix.rows[k].bytes) +
                  " bytes and row " + std::to_string(ix.rows[0].row_id) + " as " + std::to_string(ix.rows[0].bytes) +
                  ": a delta's rows are all one width, so its base has to be too";
            return false;
        }
        seed = base_fold_row(seed, want, ix.rows[k].bytes, ix.rows[k].crc64);
    }
    hex_out = base_fold_hex(seed);
    if (!book::hex_digest(hex_out, 16, "a delta's base_digest", err)) return false;
    return true;
}

// ------------------------------------------------------------------ the row, and the two names it answers to
//
// A seat is not one matrix.  One card's seat of one MoE expert is its gate|up half and its down half, two formats
// side by side (engine.cu writes the two with two copies, at gu_e_stride and at dn_off), and TP=2 answers the layer
// by summing the two cards' pairs.  So the row a delta adds itself onto is described as the segments it really is,
// in card order, and each segment is read and written in its own format.  A row described as one blob would have to
// guess which of the two formats the blob was, and a guess here seats weights, not an error.
struct Seg {
    std::size_t off = 0;      // where this segment begins inside the row
    std::size_t values = 0;   // how many numbers it holds
    std::size_t bytes = 0;    // and how many bytes it occupies
    std::string dtype;        // the name the seat's own format answers by ("iq4_xs", "f32", ...)
};

// The two halves of the codec, as function pointers over a caller's context.  to_float answers the same question
// ggml's type traits answer (a row of bytes -> values of numbers); from_float is the quantization back into the
// format the seat holds.  They are given, not looked up, so a desk test can hand over floats and the engine can hand
// over ggml without this header knowing the difference.
struct Codec {
    const void* ctx = nullptr;
    bool (*to_float)(const void* ctx, const char* dtype, const unsigned char* row, std::size_t values,
                     float* out) = nullptr;
    bool (*from_float)(const void* ctx, const char* dtype, const float* row, std::size_t values,
                       unsigned char* dst) = nullptr;
};

// What a delta bank says about itself: the basis vectors, or the channel mask.  A BITPLANE_SLICE says nothing and
// needs nothing, and present=false is that case rather than a failure.
struct Meta {
    std::vector<unsigned char> bytes;
    long long row_id = -1;
    bool present = false;
};

// Read a delta bank's meta row.  The bank's index is the only thing consulted to find it, and one pread brings it: a
// delta bank's meta row is a row like any other, above the band, and read_row() refuses it for the very reason this
// header exists -- which is why read_row_raw() (bank128.hpp) is what reaches it.
inline bool load_meta(const book::Reader& rd, Meta& out, std::string& err) {
    err.clear();
    out.bytes.clear();
    out.row_id = -1;
    out.present = false;
    if (!rd.is_open()) {
        err = "no bank is open to read a delta's meta row out of";
        return false;
    }
    const book::Idx& ix = rd.index();
    if (!book::delta_tag(ix.tag)) {
        err = "a delta's meta row was asked for in a bank tagged " + std::string(book::tag_name(ix.tag));
        return false;
    }
    long long id = -1;
    int hits = 0;
    for (const book::Row& r : ix.rows)
        if (r.row_id >= DELTA_META_ROW_ID0) {
            ++hits;
            id = r.row_id;
        }
    if (ix.tag == book::TagBitplaneSlice) {
        if (hits != 0) {
            err = ix.model_id + " is a bitplane bank and carries " + std::to_string(hits) +
                  " meta row(s), and a bitplane's plane is already a field of its index";
            return false;
        }
        return true;
    }
    if (hits != 1) {
        err = ix.model_id + " is a " + std::string(book::tag_name(ix.tag)) + " bank and carries " +
              std::to_string(hits) + " meta row(s) at or above row " + std::to_string(DELTA_META_ROW_ID0) +
              ", and it needs exactly one to be rebuilt";
        return false;
    }
    std::vector<unsigned char> hold;
    if (!rd.read_row_raw(id, hold, err)) {
        err = "the meta row " + std::to_string(id) + " of this delta bank: " + err;
        return false;
    }
    out.row_id = id;
    out.present = true;
    out.bytes.swap(hold);
    return true;
}

// The segments have to be the row: no gap, no overlap, from byte zero, and they add up to what the caller says the
// row is.  The channel count falls out of the same walk, and it is the one number every delta tag is measured in.
inline bool segs_check(const Seg* segs, int n_segs, std::size_t row_bytes, std::size_t& chans_out, std::string& err) {
    chans_out = 0;
    if (n_segs <= 0) {
        err = "a row was asked to divide between " + std::to_string(n_segs) + " segments";
        return false;
    }
    if (!segs) {
        err = "the segments a row is made of were not given";
        return false;
    }
    std::size_t at = 0;
    for (int k = 0; k < n_segs; ++k) {
        if (segs[k].values == 0) {
            err = "segment " + std::to_string(k) + " of a row holds no values";
            return false;
        }
        if (segs[k].bytes == 0) {
            err = "segment " + std::to_string(k) + " of a row holds no bytes";
            return false;
        }
        if (segs[k].dtype.empty()) {
            err = "segment " + std::to_string(k) + " of a row names no format to be read and written as";
            return false;
        }
        if (segs[k].off != at) {
            err = "segment " + std::to_string(k) + " begins at byte " + std::to_string(segs[k].off) +
                  " and the segments before it end at " + std::to_string(at) +
                  ": a row is its segments laid end to end, in order";
            return false;
        }
        at += segs[k].bytes;
        chans_out += segs[k].values;
    }
    if (at != row_bytes) {
        err = std::to_string(row_bytes) + " bytes of row are not the " + std::to_string(at) + " bytes its " +
              std::to_string(n_segs) + " segments add up to";
        return false;
    }
    if (chans_out == 0) {
        err = "a row with no channels has nothing for a delta to add itself onto";
        return false;
    }
    return true;
}

// One row rebuilt: the base's bytes, the bank's own record, and this row's delta go in; the seat's bytes come out.
//
// Every figure the math needs comes from the delta bank's index (its tag, its rank, its plane, its base digest), so
// a payload that was cut by a plan somebody edited by hand is refused before a value is added rather than seated
// with it.  The base's identity is checked by the caller against delta.base_digest -- this call cannot check what it
// cannot see, and the engine checks it once per organ, not once per row of it.
inline bool decode_row(const book::Idx& dix, const Meta& meta, const unsigned char* delta, std::size_t delta_bytes,
                       const unsigned char* base, std::size_t base_bytes, const Seg* segs, int n_segs,
                       const Codec& codec, unsigned char* dst, std::size_t dst_bytes, std::string& err) {
    err.clear();
    const std::string tag = book::tag_name(dix.tag);
    if (!book::delta_tag(dix.tag)) {
        err = tag + " is not one of the tags that add themselves onto a base";
        return false;
    }
    if (!dst || !dst_bytes) {
        err = "a decoded row was asked for with no room to put it";
        return false;
    }
    if (!base || !base_bytes) {
        err = "a delta was asked to add itself onto no base bytes";
        return false;
    }
    if (!delta || !delta_bytes) {
        err = "a delta was asked to rebuild a row from no bytes of its own";
        return false;
    }
    if (base_bytes != dst_bytes) {
        err = "the base row is " + std::to_string(base_bytes) + " bytes and the seat it is decoded into holds " +
              std::to_string(dst_bytes) + ": a delta keeps a row the width it found";
        return false;
    }
    if (!codec.to_float || !codec.from_float) {
        err = "a delta was asked to rebuild a row with no reader and no writer of the row's formats";
        return false;
    }
    std::size_t chans = 0;
    if (!segs_check(segs, n_segs, base_bytes, chans, err)) return false;

    // The width the bank says it cut, checked against the width the row actually has.  This is where a delta cut for
    // one model's width lands in a seat of another: the mask, the basis and the plane are all measured in channels,
    // and a delta measured over 4,915,200 of them does not add onto a seat of half that.
    std::size_t rank = 0, active = 0;
    long long plane = 0;
    if (dix.tag == book::TagLowrankDelta) {
        if (dix.delta.rank <= 0 || dix.delta.rank > DELTA_RANK_MAX) {
            err = "a " + tag + " bank names rank " + std::to_string(dix.delta.rank) + ", and a low-rank delta carries "
                  "between 1 and " + std::to_string(DELTA_RANK_MAX) + " coefficients a row";
            return false;
        }
        rank = (std::size_t) dix.delta.rank;
        if (delta_bytes < delta_round8(rank * 4u)) {
            err = "a " + tag + " row is " + std::to_string(delta_bytes) + " bytes and " + std::to_string(rank) +
                  " coefficients need " + std::to_string(delta_round8(rank * 4u));
            return false;
        }
        if (!meta.present) {
            err = "a " + tag + " came without the bank's meta row: the coefficients have no basis to be added with";
            return false;
        }
        if (meta.bytes.size() != delta_meta_bytes(dix.tag, (int) rank, chans)) {
            err = "the meta row is " + std::to_string(meta.bytes.size()) + " bytes and " + std::to_string(rank) +
                  " basis vectors over " + std::to_string(chans) + " channels are " +
                  std::to_string(delta_meta_bytes(dix.tag, (int) rank, chans)) +
                  ": a basis learned over one width does not add onto another";
            return false;
        }
    } else if (dix.tag == book::TagActiveChanDelta) {
        if (!meta.present) {
            err = "an active-channel delta came without the bank's meta row: there is no mask to say which channels "
                  "the row's numbers belong to";
            return false;
        }
        if (meta.bytes.size() != delta_meta_bytes(dix.tag, 0, chans)) {
            err = "the mask row is " + std::to_string(meta.bytes.size()) + " bytes and " + std::to_string(chans) +
                  " channels need " + std::to_string(delta_meta_bytes(dix.tag, 0, chans));
            return false;
        }
        active = chan_count(meta.bytes.data(), chans);
        if (active == 0) {
            err = "an active-channel delta masks no channel: the row adds itself onto nothing";
            return false;
        }
        if (delta_bytes < delta_round8(active * 4u)) {
            err = "an active-channel delta row is " + std::to_string(delta_bytes) + " bytes and " +
                  std::to_string(active) + " masked channels need " + std::to_string(delta_round8(active * 4u));
            return false;
        }
    } else {
        plane = dix.delta.plane_index;
        if (plane < 0 || plane >= DELTA_PLANES) {
            err = "a " + tag + " names plane " + std::to_string(plane) + ", and an integer split has planes 0 to " +
                  std::to_string(DELTA_PLANES - 1);
            return false;
        }
        if (delta_bytes < delta_round8((chans + 7u) / 8u)) {
            err = "a " + tag + " row is " + std::to_string(delta_bytes) + " bytes and " + std::to_string(chans) +
                  " channels need " + std::to_string(delta_round8((chans + 7u) / 8u));
            return false;
        }
    }

    // A delta whose used bytes are all zero is the base, byte for byte.  The pad bytes at the end of a row are zero by
    // construction (bank_split.hpp rounds the width up), so only the used part is looked at -- and answering with a
    // copy is what makes a zero difference the same bits and not "close enough after a round trip".
    std::size_t used = 0;
    if (dix.tag == book::TagLowrankDelta) used = rank * 4u;
    else if (dix.tag == book::TagActiveChanDelta) used = active * 4u;
    else used = (chans + 7u) / 8u;
    if (used > delta_bytes) used = delta_bytes;
    bool none = true;
    for (std::size_t k = 0; k < used; ++k)
        if (delta[k]) {
            none = false;
            break;
        }
    if (none) {
        std::memcpy(dst, base, base_bytes);
        return true;
    }

    // The difference, one float per channel.  Composed in double inside each tag (lowrank_compose_row), so the order
    // the sums are added in is the order this header says, on every machine.
    std::vector<float> diff(chans, 0.0f);
    if (dix.tag == book::TagLowrankDelta) {
        lowrank_compose_row((const float*) delta, (const float*) meta.bytes.data(), (int) rank, chans, diff.data());
    } else if (dix.tag == book::TagActiveChanDelta) {
        active_chan_compose_row((const float*) delta, meta.bytes.data(), chans, diff.data());
    } else {
        float unit = 0.f;
        if (!plane_unit_of_index(dix, unit, err)) return false;
        for (std::size_t c = 0; c < chans; ++c) diff[c] = chan_get(delta, c) ? unit : 0.0f;
    }

    // Segment by segment: read in its format, add, write back in the same format, into the same bytes it came out
    // of.  The staging buffer is the whole row and it is filled before a byte of dst moves, so a refusal in the
    // third segment leaves dst exactly as it was found.
    std::vector<unsigned char> hold(base_bytes);
    std::vector<float> row;
    std::size_t vbase = 0;
    for (int k = 0; k < n_segs; ++k) {
        const Seg& sg = segs[k];
        row.resize(sg.values);
        if (!codec.to_float(codec.ctx, sg.dtype.c_str(), base + sg.off, sg.values, row.data())) {
            err = "segment " + std::to_string(k) + " cannot be read as " + sg.dtype + ": " +
                  std::to_string(sg.bytes) + " bytes for " + std::to_string(sg.values) + " values";
            return false;
        }
        for (std::size_t c = 0; c < sg.values; ++c) {
            const float v = (float) ((double) row[c] + (double) diff[vbase + c]);
            if (v != v || v > 3.402823466385288598e38f || v < -3.402823466385288598e38f) {
                err = "the delta leaves channel " + std::to_string(vbase + c) +
                      " a value no seat can hold: a weight that is not a number is seated nowhere";
                return false;
            }
            row[c] = v;
        }
        if (!codec.from_float(codec.ctx, sg.dtype.c_str(), row.data(), sg.values, hold.data() + sg.off)) {
            err = "segment " + std::to_string(k) + " cannot be written back as " + sg.dtype + ": " +
                  std::to_string(sg.bytes) + " bytes for " + std::to_string(sg.values) + " values";
            return false;
        }
        vbase += sg.values;
    }
    std::memcpy(dst, hold.data(), base_bytes);
    return true;
}

}  // namespace fnx::delta
