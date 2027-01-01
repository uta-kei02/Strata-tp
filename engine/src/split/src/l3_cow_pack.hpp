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
//   baked (float32 -> native): F32, Q8_0, Q4_0, IQ4_NL, Q2_0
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
// What is NOT here: the i-quant super-codebooks (IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS: 256-value blocks whose encoder searches
// iq2s_grid / iq3xxs_grid / iq3s_grid and a sign table). The tables exist (strata/quant/strata-quant-common.h:1015,
// :1018, :522) and the engine DECODES them, so a revised row of those types travels through pass-through today; an
// encoder for them is Phase O3's work, and bake() says so in one line rather than quietly writing something else.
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
        {18, "IQ3_XXS",  256, sizeof(block_iq3_xxs),  false},
        {20, "IQ4_NL",   32,  sizeof(block_iq4_nl),   true},
        {21, "IQ3_S",    256, sizeof(block_iq3_s),    false},
        {22, "IQ2_S",    256, sizeof(block_iq2_s),    false},
        {23, "IQ4_XS",   256, sizeof(block_iq4_xs),   false},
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
//
// A block whose extremes are all zero gets scale 0 and the code nearest zero, which decodes to zero: a silent expert
// stays silent instead of becoming noise.
inline bool bake_span(int type, const float* x, std::size_t n_values, uint8_t* dst, std::string* why = nullptr) {
    auto no = [&](const std::string& m) { if (why) *why = m; return false; };
    const TypeFacts* tf = type_facts(type);
    if (!tf) return no("the type is one this packer has no block for");
    if (!tf->bake)
        return no(std::string(tf->name) + ": no float32 encoder here (its 256-value super-codebook search is Phase"
                  " O3's work) -- hand the bytes in with pass_through=1 instead");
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
