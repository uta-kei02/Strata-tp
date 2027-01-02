// Step 8z Phase O2 (online distillation, stage 2): the native quantization packer.
//
// What it is for. A distilled expert arrives as float32 matrices -- a visual fork's SwiGLU, a projection-compressed
// DeepSeek expert, a re-baked Qwen row -- and the engine reads experts as NATIVE quantized blocks: this card's gate
// rows, then its up rows, then this card's slice of every down row (src/expert_fill.hpp:262 fill_row). The packer is
// the one place that turns one into the other, and it is a host-only header so a desk test, a CLI and (Phase O3) an
// external distiller all call the same arithmetic.
//
// Which types, and how they are known. The type table below is not an opinion: every block size is anchored to the
// generated ggml block struct with a static_assert, so a layout change upstream is a compile error here rather than a
// row of wrong weights -- the class of damage the 2026-12-24 run measured (IQ4_XS bytes decoded as IQ4_NL,
// src/engine.cu:3590). The mother ship's own routed experts are IQ3_XXS / IQ4_NL (layer 0), IQ2_S / Q2_0 (layer 1) and
// IQ2_S / IQ4_NL (layers 2..47), measured from
// /run/media/utamaru/SSD-PUTU3C/strata_env/Strata-data/packs/iq3_s/native_experts.txt.
//
//   baked (float32 -> native): F32, Q8_0, Q4_0, IQ4_NL, Q2_0, and -- since Phase O2-b -- the four
//     super-codebook types the mother ship's own routed experts are made of: IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS
//   pass-through (native in, native out, byte exact): every type the table knows
//
// Q8_0 and Q4_0 are not re-implemented: they call the engine's own reference quantizers
// (strata/quant/act.hpp:32 / :36, defined at src/quant/act_ref.cpp:159 / :162), so a baked Q8_0 or Q4_0 row is byte
// for byte what the engine's reference path would have written. IQ4_NL and Q2_0 have no float32 encoder anywhere in
// this tree -- the loader only converts TO f32/q8_0 (src/tensor_convert.hpp:260-279) and repacks Q2_0 to Q4_0 losslessly
// (:288) -- so those two are written here, against the DECODE contract the engine actually uses
// (strata/artifact/dequant.hpp:137 IQ4_NL, :85 Q2_0) and the upstream scale rules (llama.cpp
// ggml/src/ggml-quants.c:4993 for IQ4_NL's first guess and its least-squares refine at :5011, :71 for Q2_0). A legal
// block is a legal block: the engine decodes whatever nibbles and scale a producer chose, and the round-trip test
// measures the error against the scale the bytes themselves carry.
//
// What was NOT here until Phase O2-b: the super-codebook types -- IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, the 256-value
// blocks whose values come out of iq2s_grid / iq3xxs_grid / iq3s_grid and whose signs and sub-block scales are
// packed around it. This tree has always DECODED them (src/kernels/cpu/iq_avx512.cpp:107-168, src/dsv41/
// ds4_iq_cpu.cpp:249-300) and never encoded them, which is why an expert distilled after boot could not land on a
// seat of one of those types: the mother ship's gate|up tensors ARE those types (layer 0 IQ3_XXS, layers 1..47
// IQ2_S, measured from .../packs/iq3_s/native_experts.txt, gu_in 2560 / ff_width 640 / dn_out 2560). The encoder
// section below is that missing half: a Cauchy-pruned search over the shipped tables, the sub-block scale fitted
// least-squares the way upstream fits it, and the 7-bit sign constraint of IQ3_XXS met by flipping the cheapest
// sign -- all of it host-only, no kernel, and graded in src/l3_cow_test.cpp against the engine's own decoders.
// What still has no float32 encoder: Q4_1, Q5_0/1, Q8_1, Q*_K (they arrive as pass_through, byte for byte).
//
// The geometry, in the loader's own words. A gate/up tensor is [gu_in contiguous values][ff_width rows][experts], and a
// card takes whole ROWS [ff0, ff1) of it; a down tensor is [ff_width contiguous values][dn_out rows][experts], and a
// card takes whole 32-value BLOCKS [ff0/32, ff1/32) of every row. That is exactly what src/expert_fill.hpp:187 and
// :196-197 do to the file's mapping, which is why the row this header writes is the row fill_row() would have cut --
// same order, same lengths, and no transpose anywhere: the float32 matrices are expected in the same element order the
// file's rows are in.
#ifndef SPLIT_L3_COW_PACK_HPP
#define SPLIT_L3_COW_PACK_HPP

#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>
#include <string>
#include <vector>

#include "bank128.hpp"        // crc64_xz: the checksum the manifest promises and install() re-measures
#include "expert_fill.hpp"    // slice_shape_ok(): the one rule an FF slice has, never spelled twice
#include "l3_cow.hpp"         // ManRow: the manifest the engine's install reads, and its only shape

// the generated block structs, and the codebook: the same include idiom src/kernels/cpu/iq_avx512.cpp:13-16 uses
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

#include "strata/quant/act.hpp"     // quantize_q8_0_ref / quantize_q4_0_ref: the engine's own reference encoders
#include "strata/quant/fp16.hpp"    // fp32_to_fp16: how a scale becomes the two bytes dequant reads back

namespace fnx {
namespace cowpack {

// little-endian 16-bit word at p, the way every block in this tree stores its scale
inline std::uint16_t read_u16_le(const uint8_t* p) { return (std::uint16_t) (p[0] | (p[1] << 8)); }

// ------------------------------------------------------------------ the type table
//
// `block` is the values one block covers and `bytes` is what one block costs -- the same pair src/gguf.cpp:49 answers
// for the loader, anchored here to the generated struct so the two cannot drift. `bake` is whether float32 -> native
// is implemented; every known type answers pass-through.
struct TypeFacts {
    int type = -1;
    const char* name = "";
    int block = 0;
    std::size_t bytes = 0;
    bool bake = false;
};

// the codebook IQ4_NL decodes with. The generated header carries the same sixteen values
// (strata/quant/strata-quant-common.h:1122, TU-local like every ggml table); artifact/dequant.hpp:67 keeps its own
// copy for the dequantisers. Both are static, so "the engine's table" has never been one shared symbol -- this is the
// packer's copy of the same sixteen numbers, and the round-trip test is what proves they are the same numbers.
constexpr int kIq4NlValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline const TypeFacts* type_facts(int t) {
    static const TypeFacts kFacts[] = {
        {0,  "F32",      1,   sizeof(float),          true},   // F32 has no block struct: one value is one block
        {2,  "Q4_0",     32,  sizeof(block_q4_0),     true},
        {3,  "Q4_1",     32,  sizeof(block_q4_1),     false},
        {6,  "Q5_0",     32,  sizeof(block_q5_0),     false},
        {7,  "Q5_1",     32,  sizeof(block_q5_1),     false},
        {8,  "Q8_0",     32,  sizeof(block_q8_0),     true},
        {9,  "Q8_1",     32,  sizeof(block_q8_1),     false},
        {10, "Q2_K",     256, sizeof(block_q2_K),     false},
        {11, "Q3_K",     256, sizeof(block_q3_K),     false},
        {12, "Q4_K",     256, sizeof(block_q4_K),     false},
        {13, "Q5_K",     256, sizeof(block_q5_K),     false},
        {14, "Q6_K",     256, sizeof(block_q6_K),     false},
        {18, "IQ3_XXS",  256, sizeof(block_iq3_xxs),  true},
        {20, "IQ4_NL",   32,  sizeof(block_iq4_nl),   true},
        {21, "IQ3_S",    256, sizeof(block_iq3_s),    true},
        {22, "IQ2_S",    256, sizeof(block_iq2_s),    true},
        {23, "IQ4_XS",   256, sizeof(block_iq4_xs),   true},
        {30, "BF16",     1,   2,                      false},
        {42, "Q2_0",     64,  sizeof(block_q2_0),     true},
    };
    for (std::size_t i = 0; i < sizeof(kFacts) / sizeof(kFacts[0]); ++i)
        if (kFacts[i].type == t) return &kFacts[i];
    return nullptr;
}

// the anchors. If one of these ever fails to compile, the packer's table and the engine's block layout have parted
// company -- which is the whole reason this header has a table of its own instead of numbers copied from a comment.
static_assert(sizeof(block_q2_0) == 18 && QK2_0 == 64, "Q2_0: 18 bytes per 64 values");
static_assert(sizeof(block_q4_0) == 18 && QK4_0 == 32, "Q4_0: 18 bytes per 32 values");
static_assert(sizeof(block_q8_0) == 34 && QK8_0 == 32, "Q8_0: 34 bytes per 32 values");
static_assert(sizeof(block_iq4_nl) == 18 && QK4_NL == 32, "IQ4_NL: 18 bytes per 32 values");
static_assert(sizeof(block_iq2_s) == 82 && QK_K == 256, "IQ2_S: 82 bytes per 256 values");
static_assert(sizeof(block_iq3_xxs) == 98, "IQ3_XXS: 98 bytes per 256 values");
static_assert(sizeof(block_iq3_s) == 110, "IQ3_S: 110 bytes per 256 values");
static_assert(sizeof(block_iq4_xs) == 136, "IQ4_XS: 136 bytes per 256 values");
static_assert(sizeof(kIq4NlValues) / sizeof(kIq4NlValues[0]) == 16, "IQ4_NL has sixteen codebook values");

inline std::size_t blocks_of(std::size_t n_values, int block) { return n_values / (std::size_t) block; }

// ------------------------------------------------------------------ one row's shape, from the tensors' numbers
//
// The same three widths src/expert_fill.hpp's GeoIn carries, spelled for a producer that has matrices instead of a
// mapping: how wide one gate row is (gu_in, the values a gate row quantizes end to end), how wide the FF dimension is
// (ff_width: the gate tensor's row count and the down tensor's contiguous width at once), and how many rows the down
// tensor has (dn_out). A card's slice is [ff0, ff1), whole 32-value blocks, exactly as the loader slices it.
struct Geom {
    long long gu_in = 0;      // one gate / up row, in values (the mother ship: n_embd 2560)
    long long ff_width = 0;   // the FF dimension: gate rows, and the down tensor's contiguous values
    long long dn_out = 0;     // one expert's down matrix rows (the mother ship: n_embd 2560)
    int ff0 = 0, ff1 = 0;     // this card's half-open slice, whole 32-value blocks
    int gu_type = -1, dn_type = -1;
    long long experts = 0;    // how many this layer holds: the manifest's own sanity, checked by install anyway
    int n_cards = 1;
};

struct Sizes {
    std::size_t gu_row_bytes = 0;   // one gate row, native
    std::size_t gs = 0;             // the gate|up half of a revised row: gate rows, then up rows
    std::size_t rb_dn = 0;          // one down row's slice: whole 32-value blocks
    std::size_t ds = 0;             // the down half of a revised row
    std::size_t gate_bytes = 0;     // what the caller has to hand over: the WHOLE matrices, native or float32
    std::size_t up_bytes = 0;
    std::size_t down_bytes = 0;
};

// The sizes, or the first rule broken. Every rule here is the rule src/expert_fill.hpp:170-212 applies to the file,
// stated for a producer: an empty or unaligned slice, a down type the loader can never cut (its block is not 32
// values), a gate row that is not a whole number of blocks. On a refusal `sizes` is the empty shape it started with.
inline bool row_sizes(const Geom& g, Sizes& sizes, std::string* why = nullptr) {
    auto no = [&](const std::string& m) {
        sizes = Sizes{};
        if (why) *why = m;
        return false;
    };
    if (!expert_fill::slice_shape_ok(g.ff0, g.ff1))
        return no("this card's FF slice is not whole 32-value blocks");
    if (g.gu_in <= 0 || g.ff_width <= 0 || g.dn_out <= 0)
        return no("the layer's own widths are missing");
    if ((long long) g.ff1 > g.ff_width) return no("this card's FF slice runs past the FF width");
    if (g.ff_width % 32) return no("the FF width is not a whole number of 32-value blocks");
    const TypeFacts* gu = type_facts(g.gu_type);
    if (!gu) return no("the gate|up type is one this packer has no block for");
    const TypeFacts* dn = type_facts(g.dn_type);
    if (!dn) return no("the down type is one this packer has no block for");
    if (dn->block != 32)
        return no("the down tensor is not cut by 32-value blocks, so no card's slice of it can be named");
    if (g.gu_in % gu->block) return no("a gate row is not a whole number of gate blocks");
    sizes.gu_row_bytes = blocks_of((std::size_t) g.gu_in, gu->block) * gu->bytes;
    const std::size_t rows = (std::size_t) (g.ff1 - g.ff0);
    if (!sizes.gu_row_bytes || !rows) return no("this slice leaves a row of no bytes");
    sizes.gs = 2 * rows * sizes.gu_row_bytes;
    sizes.rb_dn = blocks_of((std::size_t) (g.ff1 - g.ff0), 32) * dn->bytes;
    if (!sizes.rb_dn) return no("this slice leaves a down row of no bytes");
    sizes.ds = (std::size_t) g.dn_out * sizes.rb_dn;
    sizes.gate_bytes = (std::size_t) g.ff_width * sizes.gu_row_bytes;
    sizes.up_bytes = sizes.gate_bytes;
    sizes.down_bytes = (std::size_t) g.dn_out * blocks_of((std::size_t) g.ff_width, 32) * dn->bytes;
    if (why) *why = std::string();
    return true;
}

// ------------------------------------------------------------------ the super-codebook types (Phase O2-b)
//
// The 256-value i-quants take their values from a codebook the file names by index: iq3xxs_grid[256] four values
// each, iq3s_grid[512] four, iq2s_grid[1024] eight (strata/quant/strata-quant-common.h:1018, :1054, :758 -- the same
// tables the engine's dot kernels gather from at src/kernels/cpu/iq_avx512.cpp:117 and :135 and src/dsv41/
// ds4_iq_cpu.cpp:263-290). Every entry is a set of MAGNITUDES: the value is the sub-block's scale times the magnitude
// times one sign bit per value, so the entry that fits a group is the entry that fits its ABSOLUTE values and the
// signs are written beside it. Measured from the shipped tables (logs/tmp/s8z_o2b_probe/probe.cpp): iq3xxs
// magnitudes are 4..62, iq3s 1..15, iq2s 8..43 -- none zero, so a group of exact zeros inside a block that has a
// scale of its own still costs one step: that is the format, and no encoder of it can promise otherwise.
//
// The cost of an entry g for magnitudes a is
//      sum (a_i - db*g_i)^2  =  |a|^2 - 2*db*dot(a,g) + db^2*|g|^2,
// and because every magnitude is non-negative, dot(a,g) <= |a|*|g| (Cauchy), so no entry can cost less than
// (db*|g| - |a|)^2. Ordered by |g| the entries that can still win form ONE interval, so a search is a binary search
// for that interval plus the exact cost of what is inside it: it never passes up the best entry, and on ordinary
// weights it reads a few dozen table rows instead of all 1024. Ties go to the lowest index, so the same float32 in
// is the same bytes out on every machine and in every thread.
struct Codebook {
    int values = 0;             // values one entry covers (4 or 8)
    int entries = 0;            // 256, 512 or 1024
    const uint8_t* mag = nullptr;   // the shipped table, entry order: entries * values magnitudes
    std::vector<int> entry_of;      // candidate position -> entry index, ascending by |g|
    std::vector<float> abs_s;       // |g| per position
    std::vector<float> norm2_s;     // |g|^2 per position, so a candidate costs one multiply, not eight adds
    std::vector<uint8_t> plane;     // the same magnitudes by POSITION: plane[j*entries + position]
    float gmax = 0.0f;              // the widest magnitude the table holds -- the coverage anchor
    float mag_rms = 0.0f;           // the table's own rms magnitude
};

inline Codebook build_codebook(int type) {
    Codebook cb;
    if (type == 18) { cb.values = 4; cb.entries = 256;  cb.mag = (const uint8_t*) iq3xxs_grid; }
    else if (type == 21) { cb.values = 4; cb.entries = 512;  cb.mag = (const uint8_t*) iq3s_grid; }
    else if (type == 22) { cb.values = 8; cb.entries = 1024; cb.mag = (const uint8_t*) iq2s_grid; }
    else return cb;
    const int E = cb.entries, V = cb.values;
    cb.entry_of.resize((std::size_t) E);
    cb.abs_s.assign((std::size_t) E, 0.0f);
    cb.norm2_s.assign((std::size_t) E, 0.0f);
    cb.plane.assign((std::size_t) V * E, 0);
    std::vector<float> norm2((std::size_t) E, 0.0f);
    double sum2 = 0.0;
    for (int e = 0; e < E; ++e) {
        float s = 0.0f;
        for (int j = 0; j < V; ++j) {
            const float g = (float) cb.mag[(std::size_t) e * V + j];
            s += g * g;
            if (g > cb.gmax) cb.gmax = g;
            sum2 += (double) g * (double) g;
        }
        norm2[(std::size_t) e] = s;
        cb.entry_of[(std::size_t) e] = e;
    }
    std::sort(cb.entry_of.begin(), cb.entry_of.end(),
              [&](int x, int y) { return norm2[x] != norm2[y] ? norm2[x] < norm2[y] : x < y; });
    for (int p = 0; p < E; ++p) {
        const int e = cb.entry_of[(std::size_t) p];
        cb.abs_s[(std::size_t) p] = std::sqrt(norm2[(std::size_t) e]);
        cb.norm2_s[(std::size_t) p] = norm2[(std::size_t) e];
        for (int j = 0; j < V; ++j)
            cb.plane[(std::size_t) j * E + (std::size_t) p] = cb.mag[(std::size_t) e * V + j];
    }
    cb.mag_rms = (float) std::sqrt(sum2 / (double) ((std::size_t) E * V));
    return cb;
}

// one static per type: a function-local const is initialised once, thread-safe by the language, which is what lets
// an external distiller pack several experts at once (TSan has no complaint about it)
inline const Codebook& codebook(int type) {
    static const Codebook c18 = build_codebook(18);
    static const Codebook c21 = build_codebook(21);
    static const Codebook c22 = build_codebook(22);
    static const Codebook none = build_codebook(-1);
    switch (type) {
        case 18: return c18;
        case 21: return c21;
        case 22: return c22;
        default: return none;
    }
}

// The 7-bit sign table of IQ3_XXS: ksigns_iq2xs[128] (strata-quant-common.h:510) answers 7 bits with 8 sign bits, so
// only 128 of the 256 sign patterns of 8 values exist. Measured (logs/tmp/s8z_o2b_probe/probe.cpp and rt.cpp): they
// are exactly the EVEN-parity patterns, ksigns[0] = 0, ksigns[1] = 129, ksigns[127] = 255, and flipping any ONE bit
// of an odd pattern lands on an existing one. So an odd-parity group needs no second codebook pass: it flips the
// sign whose cost, 4*db*g*|x|, is smallest, and writes the pattern the table can answer.
struct SignMap {
    int index[256];
    SignMap() {
        for (int m = 0; m < 256; ++m) index[m] = -1;
        for (int i = 0; i < 128; ++i) index[ksigns_iq2xs[i]] = i;
    }
};

inline const SignMap& sign_map() {
    static const SignMap sm;
    return sm;
}

// The fp16 the decoder will read back, nudged up until it really is >= want. Coverage is what makes the worst case
// statable, so the scale is rounded UP: a nearest-even rounding can take the scale below the block's own extreme,
// and the largest weight of an expert is exactly the one nobody wants clipped.
inline std::uint16_t fp16_round_up_at_least(float want) {
    if (!(want > 0.0f)) return 0;
    std::uint16_t h = strata::quant::fp32_to_fp16(want);
    for (int guard = 0; guard < 4 && strata::quant::fp16_to_fp32(h) < want; ++guard) {
        if (h == 0xFFFFu) break;
        h = (std::uint16_t) (h + 1);   // the next representable fp16 above a positive value
    }
    return h;
}

// The best candidate for one group of magnitudes `ab` at the scale `db`, over the sorted candidate positions.
// The Cauchy bound says a position cannot cost less than (db*|g| - |a|)^2, so the positions that can still win are
// one interval around |a|/db. The first guess is the position nearest that point; from it the scan walks up, then
// down, and each side stops as soon as the bound drawn by the BEST cost so far is passed -- on ordinary weights the
// first few candidates collapse the interval and the walk reads tens of the table rather than all of it. Ties go to
// the lowest entry index, which makes the answer independent of the order the walk happens to visit them in.
inline int best_entry(const Codebook& cb, const float* ab, float db, float sq, float* cost_out) {
    const int E = cb.entries, V = cb.values;
    if (db <= 0.0f) { *cost_out = 1e30f; return cb.entry_of[0]; }   // no scale to fit: the smallest entry answers
    const float na = std::sqrt(sq);
    const float t = na / db;
    int pg = 0, hi = E;                                   // the first position with |g| >= t
    while (pg < hi) {
        const int mid = (pg + hi) / 2;
        if (cb.abs_s[(std::size_t) mid] < t) pg = mid + 1; else hi = mid;
    }
    if (pg >= E) pg = E - 1;
    int best_e = cb.entry_of[(std::size_t) pg];
    float best_cost = 1e30f;
    float r = 1e18f;
    auto consider = [&](int pos) {
        const uint8_t* g = cb.plane.data() + (std::size_t) pos;
        float dot = 0.0f;
        for (int j = 0; j < V; ++j) dot += ab[j] * (float) g[(std::size_t) j * E];
        const float cost = sq - 2.0f * db * dot + db * db * cb.norm2_s[(std::size_t) pos];
        const int e = cb.entry_of[(std::size_t) pos];
        if (cost < best_cost || (cost == best_cost && e < best_e)) {
            best_cost = cost;
            best_e = e;
            r = std::sqrt(cost > 0.0f ? cost : 0.0f);
        }
    };
    consider(pg);
    for (int pos = pg + 1; pos < E; ++pos) {
        if (db * cb.abs_s[(std::size_t) pos] > na + r) break;
        consider(pos);
    }
    for (int pos = pg - 1; pos >= 0; --pos) {
        if (db * cb.abs_s[(std::size_t) pos] < na - r) break;
        consider(pos);
    }
    *cost_out = best_cost;
    return best_e;
}

// One pass over one scaled sub-block at a fixed scale db: the best entry per codebook group, one sign bit per value
// (set means the value is negative, which is what every decoder of these types reads), and -- when num and den are
// asked for -- the two sums that make db optimal FOR THE ENTRIES THAT WERE PICKED, the least-squares refine
// upstream does at ggml-quants.c:5011.
inline void iq_pick_sub(const Codebook& cb, const float* sub, int n_values, float db,
                        int* entries_out, uint8_t* neg_out, double* num, double* den) {
    const int groups = n_values / cb.values;
    if (neg_out) std::memset(neg_out, 0, (std::size_t) (n_values + 7) / 8);
    double acc_num = 0.0, acc_den = 0.0;
    for (int q = 0; q < groups; ++q) {
        const float* a = sub + (std::size_t) q * cb.values;
        float ab[8];
        float sq = 0.0f;
        for (int j = 0; j < cb.values; ++j) {
            const float v = std::fabs(a[j]);
            ab[j] = v;
            sq += v * v;
        }
        float cost = 0.0f;
        const int e = best_entry(cb, ab, db, sq, &cost);
        entries_out[q] = e;
        for (int j = 0; j < cb.values; ++j) {
            const float gm = (float) cb.mag[(std::size_t) e * cb.values + j];
            if (num && den) { acc_num += (double) ab[j] * (double) gm; acc_den += (double) gm * (double) gm; }
            if (neg_out && a[j] < 0.0f) {
                const int at = q * cb.values + j;
                neg_out[at >> 3] |= (uint8_t) (1u << (at & 7));
            }
        }
    }
    if (num) *num = acc_num;
    if (den) *den = acc_den;
}

// ---- IQ3_XXS: 256 values, 98 bytes
//
// d (fp16), then 64 index bytes (four values each, in element order), then 8 words of 4 bytes -- one per 32-value
// sub-block -- holding four 7-bit sign indices and the sub-block's 4-bit multiplier in the top nibble:
//   aux32 = (m << 28) | s0 | (s1 << 7) | (s2 << 14) | (s3 << 21)
// and the value is   d * (0.5f + m) * 0.5f * magnitude   with the sign the table answers.
// Exactly what the engine reads back: ggml-quants.c:2575, src/kernels/cpu/iq_avx512.cpp:133-152, src/dsv41/
// ds4_iq_cpu.cpp:263-283.
inline bool bake_iq3_xxs(const float* x, std::size_t n_values, uint8_t* dst, std::string* why) {
    const Codebook& cb = codebook(18);
    const SignMap& sm = sign_map();
    const std::size_t nb = n_values / 256;
    int entries[64];
    uint8_t neg[32];
    for (std::size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 256;
        uint8_t* blk = dst + b * sizeof(block_iq3_xxs);
        std::memset(blk, 0, sizeof(block_iq3_xxs));
        float msb[8];
        for (int t = 0; t < 8; ++t) {
            float m = 0.0f;
            for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(xb[t * 32 + i]));
            msb[t] = m;
        }
        float need = 0.0f;
        for (int t = 0; t < 8; ++t) need = std::max(need, msb[t] / cb.gmax / 7.75f);   // (0.5f + 15) * 0.5f
        if (!std::isfinite(need)) { if (why) *why = "IQ3_XXS: a sub-block is not a number"; return false; }
        const std::uint16_t dh = fp16_round_up_at_least(need);
        const float d = strata::quant::fp16_to_fp32(dh);
        std::memcpy(blk, &dh, sizeof dh);
        if (d == 0.0f) continue;   // a silent block: every value decodes to zero, whatever the indices say
        for (int t = 0; t < 8; ++t) {
            const float* sub = xb + t * 32;
            // pass 1 at the coverage scale, to see what the codebook actually wants; pass 2 writes with the fit
            double num = 0.0, den = 0.0;
            iq_pick_sub(cb, sub, 32, msb[t] / cb.gmax, entries, neg, &num, &den);
            float m_fit = 15.0f;
            if (den > 0.0) m_fit = (float) (2.0 * (num / den) / (double) d - 0.5);
            if (!(m_fit > 0.0f)) m_fit = 0.0f;
            if (m_fit > 15.0f) m_fit = 15.0f;
            int mult = (int) std::nearbyintf(m_fit);
            if (mult < 0) mult = 0;
            if (mult > 15) mult = 15;
            float db = d * (0.5f + (float) mult) * 0.5f;
            double num2 = 0.0, den2 = 0.0;
            iq_pick_sub(cb, sub, 32, db, entries, neg, &num2, &den2);
            // one more step of the same fit: the entries picked at db have their own best db, and if that lands on a
            // DIFFERENT 4-bit multiplier the bytes should carry the better one. Most sub-blocks stop here (the second
            // fit agrees), so the cost is a second search only where it pays.
            if (den2 > 0.0) {
                const float m2 = (float) (2.0 * (num2 / den2) / (double) d - 0.5);
                int mult2 = (int) std::nearbyintf(m2);
                if (mult2 < 0) mult2 = 0;
                if (mult2 > 15) mult2 = 15;
                if (mult2 != mult) {
                    mult = mult2;
                    db = d * (0.5f + (float) mult) * 0.5f;
                    iq_pick_sub(cb, sub, 32, db, entries, neg, nullptr, nullptr);
                }
            }
            for (int i = 0; i < 8; ++i) blk[2 + (std::size_t) t * 8 + i] = (uint8_t) entries[i];
            std::uint32_t aux = ((std::uint32_t) mult) << 28;
            for (int l = 0; l < 4; ++l) {
                uint8_t mask = neg[l];
                if (__builtin_popcount(mask) & 1) {
                    // the pattern does not exist: flip the sign that costs least, 4*db*g*|x|
                    int worst = 0;
                    double best_cost = -1.0;
                    for (int j = 0; j < 8; ++j) {
                        const int e = entries[j >> 2];
                        const float g = (float) cb.mag[(std::size_t) e * 4 + (j & 3)];
                        const double cost = 4.0 * (double) db * (double) g * (double) std::fabs(sub[l * 8 + j]);
                        if (best_cost < 0.0 || cost < best_cost) { best_cost = cost; worst = j; }
                    }
                    mask ^= (uint8_t) (1 << worst);
                }
                const int idx = sm.index[mask];
                if (idx < 0) { if (why) *why = "IQ3_XXS: a sign pattern the table cannot answer"; return false; }
                aux |= ((std::uint32_t) idx) << (7 * l);
            }
            std::memcpy(blk + 2 + 64 + 4 * t, &aux, sizeof aux);
        }
    }
    if (why) *why = std::string();
    return true;
}

// ---- IQ2_S: 256 values, 82 bytes
//
// d (fp16), qs[64]: 32 index bytes (EIGHT values each) then 32 sign bytes (one bit per value, set = negative),
// qh[8]: two high bits per index (bit 8 of index 4*ib+l comes from qh[ib] bit 2l, bit 9 from bit 2l+1), and
// scales[8]: two 4-bit multipliers a byte, the low nibble covering the first 16 values of the 32-value chunk and the
// high nibble the second. The value is d * (0.5f + m) * 0.25f * magnitude.
// Read back at ggml-quants.c:2543, src/kernels/cpu/iq_avx512.cpp:107-128, src/dsv41/ds4_iq_cpu.cpp:249-261.
inline bool bake_iq2_s(const float* x, std::size_t n_values, uint8_t* dst, std::string* why) {
    const Codebook& cb = codebook(22);
    const std::size_t nb = n_values / 256;
    int entries[4];
    uint8_t neg[8];
    for (std::size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 256;
        uint8_t* blk = dst + b * sizeof(block_iq2_s);
        std::memset(blk, 0, sizeof(block_iq2_s));
        float msb[16];
        for (int t = 0; t < 16; ++t) {
            float m = 0.0f;
            for (int i = 0; i < 16; ++i) m = std::max(m, std::fabs(xb[t * 16 + i]));
            msb[t] = m;
        }
        float need = 0.0f;
        for (int t = 0; t < 16; ++t) need = std::max(need, msb[t] / cb.gmax / 3.875f);   // (0.5f + 15) * 0.25f
        if (!std::isfinite(need)) { if (why) *why = "IQ2_S: a sub-block is not a number"; return false; }
        const std::uint16_t dh = fp16_round_up_at_least(need);
        const float d = strata::quant::fp16_to_fp32(dh);
        std::memcpy(blk, &dh, sizeof dh);
        if (d == 0.0f) continue;
        int mult[16];
        float db[16];
        for (int t = 0; t < 16; ++t) {
            const float* sub = xb + t * 16;
            double num = 0.0, den = 0.0;
            iq_pick_sub(cb, sub, 16, msb[t] / cb.gmax, entries, neg, &num, &den);
            float m_fit = 15.0f;
            if (den > 0.0) m_fit = (float) (4.0 * (num / den) / (double) d - 0.5);
            if (!(m_fit > 0.0f)) m_fit = 0.0f;
            if (m_fit > 15.0f) m_fit = 15.0f;
            mult[t] = (int) std::nearbyintf(m_fit);
            if (mult[t] < 0) mult[t] = 0;
            if (mult[t] > 15) mult[t] = 15;
            db[t] = d * (0.5f + (float) mult[t]) * 0.25f;
        }
        for (int ib = 0; ib < 8; ++ib) {
            // two 16-value sub-blocks, four 8-value groups, in the order the decoder walks them
            uint8_t hi_bits = 0;
            for (int half = 0; half < 2; ++half) {
                const int t = ib * 2 + half;
                const float* sub = xb + t * 16;
                double num2 = 0.0, den2 = 0.0;
                iq_pick_sub(cb, sub, 16, db[t], entries, neg, &num2, &den2);
                if (den2 > 0.0) {   // one more step of the same fit, taken only where it moves the multiplier
                    const float m2 = (float) (4.0 * (num2 / den2) / (double) d - 0.5);
                    int m_use = (int) std::nearbyintf(m2);
                    if (m_use < 0) m_use = 0;
                    if (m_use > 15) m_use = 15;
                    if (m_use != mult[t]) {
                        mult[t] = m_use;
                        db[t] = d * (0.5f + (float) m_use) * 0.25f;
                        iq_pick_sub(cb, sub, 16, db[t], entries, neg, nullptr, nullptr);
                    }
                }
                for (int l = 0; l < 2; ++l) {
                    const int gi = half * 2 + l;               // this chunk's group 0..3
                    const int e = entries[l];
                    blk[2 + (std::size_t) ib * 4 + gi] = (uint8_t) (e & 0xFF);
                    hi_bits |= (uint8_t) ((((e >> 8) & 1) << (2 * gi)) | (((e >> 9) & 1) << (2 * gi + 1)));
                    const int sb = ib * 4 + gi;                // the sign byte of these 8 values
                    blk[2 + 32 + sb] = neg[l];
                }
            }
            blk[2 + 64 + ib] = hi_bits;
            blk[2 + 64 + 8 + ib] = (uint8_t) ((mult[ib * 2] & 15) | ((mult[ib * 2 + 1] & 15) << 4));
        }
    }
    if (why) *why = std::string();
    return true;
}

// ---- IQ3_S: 256 values, 110 bytes
//
// d (fp16), qs[64] index bytes (four values each), qh[8] (one bit per index: bit 8, one byte per 32-value chunk),
// signs[32] (one bit per value), scales[4] (two 4-bit multipliers a byte). The value is d * (1 + 2*m) * magnitude.
// Read back at ggml-quants.c:2607 and src/kernels/cpu/iq_avx512.cpp:142-168.
inline bool bake_iq3_s(const float* x, std::size_t n_values, uint8_t* dst, std::string* why) {
    const Codebook& cb = codebook(21);
    const std::size_t nb = n_values / 256;
    int entries[8];
    uint8_t neg[4];
    for (std::size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 256;
        uint8_t* blk = dst + b * sizeof(block_iq3_s);
        std::memset(blk, 0, sizeof(block_iq3_s));
        float msb[8];
        for (int t = 0; t < 8; ++t) {
            float m = 0.0f;
            for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(xb[t * 32 + i]));
            msb[t] = m;
        }
        float need = 0.0f;
        for (int t = 0; t < 8; ++t) need = std::max(need, msb[t] / cb.gmax / 31.0f);   // 1 + 2*15
        if (!std::isfinite(need)) { if (why) *why = "IQ3_S: a sub-block is not a number"; return false; }
        const std::uint16_t dh = fp16_round_up_at_least(need);
        const float d = strata::quant::fp16_to_fp32(dh);
        std::memcpy(blk, &dh, sizeof dh);
        if (d == 0.0f) continue;
        int mult[8];
        for (int t = 0; t < 8; ++t) {
            const float* sub = xb + t * 32;
            double num = 0.0, den = 0.0;
            iq_pick_sub(cb, sub, 32, msb[t] / cb.gmax, entries, neg, &num, &den);
            float m_fit = 15.0f;
            if (den > 0.0) m_fit = (float) (((num / den) / (double) d - 1.0) / 2.0);
            if (!(m_fit > 0.0f)) m_fit = 0.0f;
            if (m_fit > 15.0f) m_fit = 15.0f;
            mult[t] = (int) std::nearbyintf(m_fit);
            if (mult[t] < 0) mult[t] = 0;
            if (mult[t] > 15) mult[t] = 15;
            float db = d * (1.0f + 2.0f * (float) mult[t]);
            double num2 = 0.0, den2 = 0.0;
            iq_pick_sub(cb, sub, 32, db, entries, neg, &num2, &den2);
            if (den2 > 0.0) {   // the same one more step as the other two types
                const float m2 = (float) (((num2 / den2) / (double) d - 1.0) / 2.0);
                int m_use = (int) std::nearbyintf(m2);
                if (m_use < 0) m_use = 0;
                if (m_use > 15) m_use = 15;
                if (m_use != mult[t]) {
                    mult[t] = m_use;
                    db = d * (1.0f + 2.0f * (float) m_use);
                    iq_pick_sub(cb, sub, 32, db, entries, neg, nullptr, nullptr);
                }
            }
            uint8_t hi = 0;
            for (int i = 0; i < 8; ++i) {
                const int e = entries[i];
                blk[2 + (std::size_t) t * 8 + i] = (uint8_t) (e & 0xFF);
                hi |= (uint8_t) (((e >> 8) & 1) << i);
            }
            blk[2 + 64 + t] = hi;
            for (int l = 0; l < 4; ++l) blk[2 + 64 + 8 + (std::size_t) t * 4 + l] = neg[l];
            blk[2 + 64 + 8 + 32 + (t >> 1)] |= (uint8_t) ((mult[t] & 15) << (4 * (t & 1)));
        }
    }
    if (why) *why = std::string();
    return true;
}

// ---- IQ4_XS: 256 values, 136 bytes
//
// d (fp16), scales_h (u16, two bits per 32-value sub-block), scales_l[4] (four bits a sub-block), qs[128] (one byte
// per value PAIR: low nibble is element j, high nibble is element j + 16). The value is
//   (d * (ls - 32)) * kvalues_iq4nl[nibble]
// with ls the two halves joined -- exactly src/../include/strata/artifact/dequant.hpp:247, which the unit test uses
// to grade these bytes rather than a description of them. ls <= 32 makes the scale negative and the codebook's own
// sign does the rest, which is how upstream writes it; nothing here depends on that, because every nibble is chosen
// against the value the bytes will actually decode to.
inline bool bake_iq4_xs(const float* x, std::size_t n_values, uint8_t* dst, std::string* why) {
    const std::size_t nb = n_values / 256;
    for (std::size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * 256;
        uint8_t* blk = dst + b * sizeof(block_iq4_xs);
        std::memset(blk, 0, sizeof(block_iq4_xs));
        float mx[8], mn[8];
        float need = 0.0f;
        for (int t = 0; t < 8; ++t) {
            float hi = 0.0f, lo = 0.0f;
            for (int i = 0; i < 32; ++i) {
                const float v = xb[t * 32 + i];
                if (v > hi) hi = v;
                if (v < lo) lo = v;
            }
            mx[t] = hi; mn[t] = lo;
            // with dl = -d*k (k = 32 - ls) the representable span is [-113*d*k, +127*d*k]
            const float want = std::max(hi / 127.0f, -lo / 113.0f);
            if (want > need) need = want;
        }
        if (!std::isfinite(need)) { if (why) *why = "IQ4_XS: a sub-block is not a number"; return false; }
        const std::uint16_t dh = fp16_round_up_at_least(need / 32.0f);
        const float d = strata::quant::fp16_to_fp32(dh);
        std::memcpy(blk, &dh, sizeof dh);
        if (d == 0.0f) continue;
        std::uint16_t sh = 0;
        for (int t = 0; t < 8; ++t) {
            float k_need = 0.0f;
            const float want = std::max(mx[t] / 127.0f, -mn[t] / 113.0f);
            if (want > 0.0f) k_need = (float) std::ceil((double) want / (double) d);
            if (k_need > 32.0f) k_need = 32.0f;
            int k_best = 0;
            double err_best = -1.0;
            const int k0 = (int) k_need;
            for (int cand_i = 0; cand_i < 3; ++cand_i) {
                const int k = k0 - cand_i;
                if (k < 0 || k > 32) continue;
                const float dl = -d * (float) k;   // what (ls - 32) will be with ls = 32 - k
                double err = 0.0;
                for (int i = 0; i < 32; ++i) {
                    float best = 1e30f;
                    for (int v = 0; v < 16; ++v) {
                        const float got = dl * (float) kIq4NlValues[v];
                        const float e = std::fabs(got - xb[t * 32 + i]);
                        if (e < best) best = e;
                    }
                    err += (double) best * (double) best;
                }
                if (err_best < 0.0 || err < err_best) { err_best = err; k_best = k; }
            }
            const int ls = 32 - k_best;
            blk[4 + (t >> 1)] |= (uint8_t) ((ls & 15) << (4 * (t & 1)));
            sh |= (uint16_t) (((ls >> 4) & 3) << (2 * t));
            const float dl = -d * (float) k_best;
            for (int j = 0; j < 16; ++j) {
                int lo_v = 0, hi_v = 0;
                float be = 1e30f, bn = 1e30f;
                for (int v = 0; v < 16; ++v) {
                    const float cv = (float) kIq4NlValues[v];
                    const float e0 = std::fabs(dl * cv - xb[t * 32 + j]);
                    if (e0 < be) { be = e0; lo_v = v; }
                    const float e1 = std::fabs(dl * cv - xb[t * 32 + 16 + j]);
                    if (e1 < bn) { bn = e1; hi_v = v; }
                }
                blk[8 + (std::size_t) t * 16 + j] = (uint8_t) (lo_v | (hi_v << 4));
            }
        }
        std::memcpy(blk + 2, &sh, sizeof sh);
    }
    if (why) *why = std::string();
    return true;
}

// ------------------------------------------------------------------ the same contract, read back
//
// What a producer must be able to ask: "the bytes I wrote decode to what I meant". Every function here is the
// DECODE the engine performs, written from the reference decoders of the format (ggml-quants.c:2543 IQ2_S, :2575
// IQ3_XXS, :2607 IQ3_S, :2743 IQ4_XS) and checked against the engine's own host dequantizers for the types it
// already has (strata/artifact/dequant.hpp:85 Q2_0, :137 IQ4_NL, :247 IQ4_XS) -- the unit test grades that equality
// byte for byte, so "written from" is not a promise but a measured thing. The types the engine's family owns
// (Q4_0, Q8_0) answer here only as a refusal, so nobody mistakes this for a second copy of a decoder.
inline bool decode_span(int type, const uint8_t* blocks, std::size_t n_values, float* out, std::string* why = nullptr) {
    auto no = [&](const std::string& m) { if (why) *why = m; return false; };
    const TypeFacts* tf = type_facts(type);
    if (!tf) return no("the type is one this packer has no block for");
    if (!blocks || !out) return no("a span this packer was asked to read has no bytes");
    if (n_values % (std::size_t) tf->block) return no("a span is not a whole number of blocks");
    const std::size_t nb = blocks_of(n_values, tf->block);
    if (type == 0) {
        std::memcpy(out, blocks, n_values * sizeof(float));
    } else if (type == 20) {           // IQ4_NL: d * kvalues[nibble], low nibble element j, high element j + 16
        for (std::size_t b = 0; b < nb; ++b) {
            const float d = strata::quant::fp16_to_fp32(read_u16_le(blocks + b * sizeof(block_iq4_nl)));
            const uint8_t* qs = blocks + b * sizeof(block_iq4_nl) + 2;
            for (int j = 0; j < QK4_NL / 2; ++j) {
                out[b * QK4_NL + j] = d * (float) kIq4NlValues[qs[j] & 15];
                out[b * QK4_NL + 16 + j] = d * (float) kIq4NlValues[qs[j] >> 4];
            }
        }
    } else if (type == 42) {           // Q2_0: (code - 1) * d, four codes a byte, first value low
        for (std::size_t b = 0; b < nb; ++b) {
            const float d = strata::quant::fp16_to_fp32(read_u16_le(blocks + b * sizeof(block_q2_0)));
            const uint8_t* qs = blocks + b * sizeof(block_q2_0) + 2;
            for (int j = 0; j < QK2_0; ++j) {
                const int code = (qs[j >> 2] >> (2 * (j & 3))) & 3;
                out[b * QK2_0 + j] = ((float) code - 1.0f) * d;
            }
        }
    } else if (type == 23) {           // IQ4_XS
        for (std::size_t b = 0; b < nb; ++b) {
            const uint8_t* p = blocks + b * sizeof(block_iq4_xs);
            const float d = strata::quant::fp16_to_fp32(read_u16_le(p));
            const std::uint16_t sh = read_u16_le(p + 2);
            for (int t = 0; t < 8; ++t) {
                const int ls = ((p[4 + (t >> 1)] >> (4 * (t & 1))) & 15) | (((sh >> (2 * t)) & 3) << 4);
                const float dl = d * (float) (ls - 32);
                for (int j = 0; j < 16; ++j) {
                    const uint8_t q = p[8 + t * 16 + j];
                    out[b * 256 + t * 32 + j] = dl * (float) kIq4NlValues[q & 15];
                    out[b * 256 + t * 32 + 16 + j] = dl * (float) kIq4NlValues[q >> 4];
                }
            }
        }
    } else if (type == 18) {           // IQ3_XXS
        for (std::size_t b = 0; b < nb; ++b) {
            const uint8_t* p = blocks + b * sizeof(block_iq3_xxs);
            const float d = strata::quant::fp16_to_fp32(read_u16_le(p));
            for (int t = 0; t < 8; ++t) {
                std::uint32_t aux;
                std::memcpy(&aux, p + 2 + 64 + 4 * t, sizeof aux);
                const float db = d * (0.5f + (float) (aux >> 28)) * 0.5f;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t signs = ksigns_iq2xs[(aux >> (7 * l)) & 127];
                    const uint8_t* g1 = (const uint8_t*) (iq3xxs_grid + p[2 + (std::size_t) t * 8 + 2 * l]);
                    const uint8_t* g2 = (const uint8_t*) (iq3xxs_grid + p[2 + (std::size_t) t * 8 + 2 * l + 1]);
                    for (int j = 0; j < 4; ++j) {
                        const float s1 = (signs & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                        const float s2 = (signs & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f;
                        out[b * 256 + t * 32 + l * 8 + j] = db * (float) g1[j] * s1;
                        out[b * 256 + t * 32 + l * 8 + 4 + j] = db * (float) g2[j] * s2;
                    }
                }
            }
        }
    } else if (type == 21) {           // IQ3_S
        for (std::size_t b = 0; b < nb; ++b) {
            const uint8_t* p = blocks + b * sizeof(block_iq3_s);
            const float d = strata::quant::fp16_to_fp32(read_u16_le(p));
            for (int t = 0; t < 8; ++t) {
                const int mult = (p[2 + 64 + 8 + 32 + (t >> 1)] >> (4 * (t & 1))) & 15;
                const float db = d * (1.0f + 2.0f * (float) mult);
                const uint8_t hi = p[2 + 64 + t];
                for (int l = 0; l < 4; ++l) {
                    const uint8_t signs = p[2 + 64 + 8 + (std::size_t) t * 4 + l];
                    const int i1 = p[2 + (std::size_t) t * 8 + 2 * l] | (((hi >> (2 * l)) & 1) << 8);
                    const int i2 = p[2 + (std::size_t) t * 8 + 2 * l + 1] | (((hi >> (2 * l + 1)) & 1) << 8);
                    const uint8_t* g1 = (const uint8_t*) (iq3s_grid + i1);
                    const uint8_t* g2 = (const uint8_t*) (iq3s_grid + i2);
                    for (int j = 0; j < 4; ++j) {
                        const float s1 = (signs & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                        const float s2 = (signs & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f;
                        out[b * 256 + t * 32 + l * 8 + j] = db * (float) g1[j] * s1;
                        out[b * 256 + t * 32 + l * 8 + 4 + j] = db * (float) g2[j] * s2;
                    }
                }
            }
        }
    } else if (type == 22) {           // IQ2_S
        for (std::size_t b = 0; b < nb; ++b) {
            const uint8_t* p = blocks + b * sizeof(block_iq2_s);
            const float d = strata::quant::fp16_to_fp32(read_u16_le(p));
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t hi = p[2 + 64 + ib];
                const uint8_t sc = p[2 + 72 + ib];
                for (int half = 0; half < 2; ++half) {
                    const int mult = (sc >> (4 * half)) & 15;
                    const float db = d * (0.5f + (float) mult) * 0.25f;
                    for (int l = 0; l < 2; ++l) {
                        const int gi = half * 2 + l;
                        const int idx = p[2 + (std::size_t) ib * 4 + gi] |
                                        ((((hi >> (2 * gi)) & 1) << 8) | (((hi >> (2 * gi + 1)) & 1) << 9));
                        const uint8_t* g = (const uint8_t*) (iq2s_grid + idx);
                        const uint8_t* sg = (const uint8_t*) (p + 2 + 32 + (std::size_t) ib * 4 + gi);
                        for (int j = 0; j < 8; ++j) {
                            const float s = (sg[0] & kmask_iq2xs[j]) ? -1.0f : 1.0f;
                            out[b * 256 + ib * 32 + gi * 8 + j] = db * (float) g[j] * s;
                        }
                    }
                }
            }
        }
    } else {
        return no(std::string(tf->name) + ": this packer does not decode it; the engine's own dequantizer is"
                  " strata/artifact/dequant.hpp");
    }
    if (why) *why = std::string();
    return true;
}

// ------------------------------------------------------------------ one span, float32 -> native
//
// `n_values` must be a whole number of the type's blocks, and `dst` must hold blocks * bytes. The rules, per type:
//
//   F32    the values themselves (native float32, little-endian like everything else this tree reads)
//   Q8_0   strata::quant::quantize_q8_0_ref -- the engine's own reference, byte exact
//   Q4_0   strata::quant::quantize_q4_0_ref -- the same
//   IQ4_NL scale first from the block's own extremes (upstream's first guess, ggml-quants.c:4993: -max / values[0]),
//          then one least-squares refine with weight x*x (the same refine upstream at :5011), then the scale is
//          rounded to a half and the nibbles are chosen as nearest-by-midpoint AGAINST THE STORED SCALE, so what the
//          bytes say is what the bytes hold. The engine decodes d * kvalues_iq4nl[nibble]
//          (strata/artifact/dequant.hpp:137), so the worst error a block can carry is half the widest gap in the
//          codebook, times the scale: 12 * |d|.
//   Q2_0   scale = max(-min, max/2), which is the rule that guarantees -d <= min and max <= 2d, so every value in the
//          block is inside the representable range and the nearest of the grid {-d, 0, d, 2d} is within d/2 of it.
//          The codes are (value/d)+1 clamped to [0,3], packed four to a byte with the first value in the low bits --
//          read back exactly as strata/artifact/dequant.hpp:85 does, (code - 1) * d.
//   IQ3_XXS / IQ3_S / IQ2_S / IQ4_XS  the super-codebook rows of this section (Phase O2-b): a Cauchy-pruned walk over
//          the shipped grid, the sub-block multiplier fitted least-squares, and IQ3_XXS's 7-bit sign constraint met
//          by flipping the cheapest sign. Graded against the engine's own decoder in src/l3_cow_test.cpp.
//
// A block whose extremes are all zero gets scale 0 and the code nearest zero, which decodes to zero: a silent expert
// stays silent instead of becoming noise.
inline bool bake_span(int type, const float* x, std::size_t n_values, uint8_t* dst, std::string* why = nullptr) {
    auto no = [&](const std::string& m) { if (why) *why = m; return false; };
    const TypeFacts* tf = type_facts(type);
    if (!tf) return no("the type is one this packer has no block for");
    if (!tf->bake)
        return no(std::string(tf->name) + ": no float32 encoder here -- hand the bytes in with pass_through=1 instead");
    if (!x || !dst) return no("a span this packer was asked to quantize has no bytes");
    if (n_values == 0 || n_values % (std::size_t) tf->block)
        return no(std::string(tf->name) + ": a span is not a whole number of blocks");
    const std::size_t nb = blocks_of(n_values, tf->block);

    if (tf->type == 0) {  // F32: the values are the blocks
        std::memcpy(dst, x, n_values * sizeof(float));
        if (why) *why = std::string();
        return true;
    }
    if (tf->type == 8) {  // the engine's own Q8_0 reference
        strata::quant::quantize_q8_0_ref(x, dst, (std::int64_t) n_values);
        if (why) *why = std::string();
        return true;
    }
    if (tf->type == 2) {  // ... and Q4_0
        strata::quant::quantize_q4_0_ref(x, dst, (std::int64_t) n_values);
        if (why) *why = std::string();
        return true;
    }
    if (tf->type == 18) return bake_iq3_xxs(x, n_values, dst, why);   // the mother ship's layer 0 gate|up
    if (tf->type == 22) return bake_iq2_s(x, n_values, dst, why);     // ... and layers 1..47
    if (tf->type == 21) return bake_iq3_s(x, n_values, dst, why);
    if (tf->type == 23) return bake_iq4_xs(x, n_values, dst, why);
    if (tf->type == 20) {  // IQ4_NL: 32 values, 18 bytes, f16 scale then sixteen nibbles
        for (std::size_t b = 0; b < nb; ++b) {
            const float* xb = x + b * (std::size_t) QK4_NL;
            uint8_t* qs = dst + b * sizeof(block_iq4_nl) + 2;
            // the codebook is ascending, so the nearest index is the first interval t falls into, with the interval
            // bounds at the midpoints of neighbouring values (ggml-quants.c:4969). One function, because the nibble
            // pass below needs it twice per byte and an index chosen in two places is an index that can disagree.
            for (int j = 0; j < QK4_NL / 2; ++j) qs[j] = 0;
            float max = 0.0f, min = 0.0f;
            for (int j = 0; j < QK4_NL; ++j) {
                if (xb[j] > max) max = xb[j];
                if (xb[j] < min) min = xb[j];
            }
            if (max == 0.0f && min == 0.0f) continue;   // scale 0, nibbles 8 below: zero in, zero out
            // The scale is chosen to COVER the block first, and only then refined. With a negative scale -- the sign
            // upstream starts from as well (ggml-quants.c:4993 takes d = max / values[0], and values[0] is -127) --
            // the representable range is [-113|d|, +127|d|], so covering needs |d| >= max/127 and |d| >= -min/113.
            // Coverage is what makes the worst case statable: every value then lands inside the codebook's span and
            // the nearest index is at most half the widest gap away, 12 units, i.e. 12 * |d|. A pure least-squares
            // fit (the refine upstream does at :5011) is allowed only when it does not break that, which is the
            // difference between "the refine helped" and "the refine clipped an expert's largest weight".
            const float need = (max / 127.0f > -min / 113.0f) ? max / 127.0f : -min / 113.0f;
            if (need <= 0.0f) continue;
            float d = -need;
            auto nearest_iq4nl = [](float t) {
                for (int c = 0; c < 15; ++c) {
                    const float mid = 0.5f * ((float) kIq4NlValues[c] + (float) kIq4NlValues[c + 1]);
                    if (t <= mid) return c;
                }
                return 15;
            };
            for (int pass = 0; pass < 2; ++pass) {
                const float id = 1.0f / d;
                float sqx = 0.0f, sq2 = 0.0f;
                for (int j = 0; j < QK4_NL; ++j) {
                    const int k = nearest_iq4nl(xb[j] * id);
                    const float q = (float) kIq4NlValues[k];
                    const float w = xb[j] * xb[j];
                    sqx += w * q * xb[j];
                    sq2 += w * q * q;
                }
                if (pass == 0) {
                    if (sq2 > 0.0f) {
                        const float fit = sqx / sq2;   // the refine upstream does at ggml-quants.c:5011
                        if (fit < 0.0f && -fit >= need) d = fit;   // keep it only while the block stays covered
                    }
                    continue;
                }
                break;   // the second pass writes the nibbles for the scale that is standing
            }
            if (!(d != 0.0f) || !std::isfinite(d)) return no("IQ4_NL: a block's scale is not a number");
            const std::uint16_t dh = strata::quant::fp32_to_fp16(d);
            std::memcpy(dst + b * sizeof(block_iq4_nl), &dh, sizeof dh);
            const float stored = strata::quant::fp16_to_fp32(dh);
            if (stored == 0.0f) continue;
            const float id = 1.0f / stored;
            // one nibble pair per byte, and the pair is (element j, element j + 16) -- NOT (element 2j, element 2j+1):
            // the engine reads low nibble of qs[j] as element j and the high nibble as element j + 16
            // (strata/artifact/dequant.hpp:140-141), so a producer that packs adjacent elements into adjacent nibbles
            // writes a row that decodes as a permutation of itself. Nothing else would notice.
            for (int j = 0; j < QK4_NL / 2; ++j) {
                const int k_lo = nearest_iq4nl(xb[j] * id);
                const int k_hi = nearest_iq4nl(xb[j + QK4_NL / 2] * id);
                qs[j] = (uint8_t) (k_lo | (k_hi << 4));
            }
        }
        if (why) *why = std::string();
        return true;
    }
    // Q2_0: 64 values, 18 bytes: f16 scale, then four 2-bit codes per byte, first value in the low bits
    for (std::size_t b = 0; b < nb; ++b) {
        const float* xb = x + b * (std::size_t) QK2_0;
        uint8_t* qs = dst + b * sizeof(block_q2_0) + 2;
        for (int j = 0; j < QK2_0 / 4; ++j) qs[j] = 0;
        float max = 0.0f, min = 0.0f;
        for (int j = 0; j < QK2_0; ++j) {
            if (xb[j] > max) max = xb[j];
            if (xb[j] < min) min = xb[j];
        }
        const float d = (-min > max / 2.0f) ? -min : max / 2.0f;
        const std::uint16_t dh = strata::quant::fp32_to_fp16(d);
        std::memcpy(dst + b * sizeof(block_q2_0), &dh, sizeof dh);
        const float stored = strata::quant::fp16_to_fp32(dh);
        if (stored == 0.0f) continue;   // every code 1 decodes to zero, and the bytes are already zero
        const float id = 1.0f / stored;
        for (int j = 0; j < QK2_0; ++j) {
            int code = (int) std::nearbyintf(xb[j] * id) + 1;
            if (code < 0) code = 0;
            if (code > 3) code = 3;
            qs[j >> 2] = (uint8_t) (qs[j >> 2] | (code << (2 * (j & 3))));
        }
    }
    if (why) *why = std::string();
    return true;
}

// ------------------------------------------------------------------ one expert row, cut for one card
//
// The two halves come out in the order every reader of this tree expects: this card's gate rows [ff0, ff1), then its
// up rows, then its slice of each of the dn_out down rows (src/expert_fill.hpp:277-283, byte for byte). `native`
// switches between the two ways a producer arrives:
//
//   native=false  gate / up / down are float32, one matrix each, row stride as named. Quantized block by block.
//   native=true   gate / up / down are ALREADY this type's blocks, whole matrices. Then the slice is a byte copy of
//                 the same ranges -- which is how an expert lifted out of another GGUF travels without being touched.
struct RowOut {
    std::vector<uint8_t> gu, dn;
    unsigned long long gu_crc = 0, dn_crc = 0;
};

inline bool pack_row(const Geom& g, bool native, const void* gate, const void* up, const void* down,
                     RowOut& out, std::string& why) {
    out = RowOut();
    Sizes sz;
    if (!row_sizes(g, sz, &why)) return false;
    const TypeFacts* gu = type_facts(g.gu_type);
    const TypeFacts* dn = type_facts(g.dn_type);
    if (!gu || !dn) { why = "a type of this row is unknown"; return false; }
    if (!gate || !up || !down) { why = "a matrix of this expert is missing"; return false; }
    const std::size_t rows = (std::size_t) (g.ff1 - g.ff0);
    const std::size_t gu_in = (std::size_t) g.gu_in;
    const std::size_t ff_width = (std::size_t) g.ff_width;
    const std::size_t dn_out = (std::size_t) g.dn_out;
    const std::size_t gu_mat_row = native ? sz.gu_row_bytes : gu_in * sizeof(float);
    const std::size_t dn_mat_row = native ? blocks_of(ff_width, 32) * dn->bytes : ff_width * sizeof(float);
    const std::size_t dn_slice_values = (std::size_t) (g.ff1 - g.ff0);
    const std::size_t dn_slice_first = (std::size_t) g.ff0;
    out.gu.assign(sz.gs, 0);
    out.dn.assign(sz.ds, 0);
    for (std::size_t i = 0; i < rows; ++i) {
        const std::size_t src_row = (std::size_t) g.ff0 + i;
        const uint8_t* srcs[2] = {(const uint8_t*) gate + src_row * gu_mat_row,
                                  (const uint8_t*) up + src_row * gu_mat_row};
        uint8_t* dsts[2] = {out.gu.data() + i * sz.gu_row_bytes,
                            out.gu.data() + sz.gs / 2 + i * sz.gu_row_bytes};
        for (int h = 0; h < 2; ++h) {
            if (native) std::memcpy(dsts[h], srcs[h], sz.gu_row_bytes);
            else if (!bake_span(g.gu_type, (const float*) srcs[h], gu_in, dsts[h], &why)) return false;
        }
    }
    for (std::size_t o = 0; o < dn_out; ++o) {
        const uint8_t* src = (const uint8_t*) down + o * dn_mat_row;
        uint8_t* dst = out.dn.data() + o * sz.rb_dn;
        if (native) {
            const std::size_t first_block = (std::size_t) g.ff0 / 32;
            std::memcpy(dst, src + first_block * dn->bytes, sz.rb_dn);
        } else if (!bake_span(g.dn_type, (const float*) src + dn_slice_first, dn_slice_values, dst, &why)) {
            return false;
        }
    }
    out.gu_crc = bank128::crc64_xz(out.gu.data(), out.gu.size());
    out.dn_crc = bank128::crc64_xz(out.dn.data(), out.dn.size());
    why.clear();
    return true;
}

// ------------------------------------------------------------------ manifest + blob: the two files install reads
//
// One row per (card, layer, expert), written in the order the blob is filled: each row's gate|up half then its down
// half, back to back. src/l3_cow.hpp's apply_manifest() recomputes those offsets from the same lengths, so there is
// one contract and it cannot be read two ways.
struct PackedRow {
    int card = 0, layer = 0;
    long long expert = 0;
    std::vector<uint8_t> gu, dn;
    cow::ManRow man() const {
        cow::ManRow m;
        m.card = card;
        m.layer = layer;
        m.expert = expert;
        m.gu_bytes = gu.size();
        m.dn_bytes = dn.size();
        m.gu_crc = bank128::crc64_xz(gu.data(), gu.size());
        m.dn_crc = bank128::crc64_xz(dn.data(), dn.size());
        return m;
    }
};

inline std::vector<uint8_t> make_blob(const std::vector<PackedRow>& rows) {
    std::vector<uint8_t> blob;
    std::size_t total = 0;
    for (std::size_t k = 0; k < rows.size(); ++k) total += rows[k].gu.size() + rows[k].dn.size();
    blob.reserve(total);
    for (std::size_t k = 0; k < rows.size(); ++k) {
        blob.insert(blob.end(), rows[k].gu.begin(), rows[k].gu.end());
        blob.insert(blob.end(), rows[k].dn.begin(), rows[k].dn.end());
    }
    return blob;
}

inline std::vector<cow::ManRow> manifest_rows(const std::vector<PackedRow>& rows, int gu_type, int dn_type) {
    std::vector<cow::ManRow> out;
    out.reserve(rows.size());
    for (std::size_t k = 0; k < rows.size(); ++k) {
        cow::ManRow m = rows[k].man();
        m.gu_type = (std::uint32_t) gu_type;
        m.dn_type = (std::uint32_t) dn_type;
        out.push_back(m);
    }
    return out;
}

}  // namespace cowpack
}  // namespace fnx

#endif  // SPLIT_L3_COW_PACK_HPP
