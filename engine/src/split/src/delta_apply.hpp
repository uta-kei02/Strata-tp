// Step 3a: adding a graduated difference onto a prompt pass at the output, on one card, in float.
//
// docs/step3_delta_fold_design.md 2 chose the third way of applying a delta (method C, "output side separated
// addition") and rejected the other two for this step: a delta is added to what a GEMM already answered, so nothing
// is requantized, no codebook has to be reimplemented per format, and the arithmetic does not care which GPU
// generation runs it. The rule is one line of algebra:
//
//     out[p][r] = sum_c W_base[r][c] * x[p][c] + sum_c ( sum_j coef[j] * basis[j][wide(r,c)] ) * x[p][c]
//
// with `wide(r,c)` the channel this seat's element really is in the row the delta was measured over (the same row
// l2_naturalize.hpp's wide_geometry() describes, and the same one a delta bank's meta row is cut against). The base
// GEMM stays what it is - src/moe_mma.cuh's k_moe_mma reads the base's quantized bytes out of a slot exactly as it
// reads them today - and this header adds the other term afterwards.
//
// Why the math lives here and nowhere else: the same numbers have to come out of a desk test built by plain g++ and
// out of a kernel compiled for sm_75 and sm_120, and Step 2b's one lesson was that a composition written down twice
// drifts (src/delta_decode.hpp:58-60 says the same thing about the fold). So every arithmetic step below is written
// once, with fmaf() rather than "*" and "+" - fmaf is correctly rounded and fused on both sides, which is what makes
// the parity test a parity test rather than a tolerance test. No tensor core, no ldmatrix, no mma instruction
// appears here: a pure FMA chain answers on sm_70, sm_75, sm_120, and (with the FNX_HIP guard src/hip already
// provides) on gfx11/gfx12 without a line of assembly.
//
// The statelessness is deliberate too (design 5): the kernel takes `x`, `basis`, `coef` and `out` by pointer, so a
// later step can feed it a session's own coefficients over one shared base copy, or run it on a decode window,
// without the kernel knowing anything about a pass, a slot, a lease or a card.
#pragma once

#include <cstddef>
#include <cstdint>

// BigJob is the job record the prompt path's GEMMs read (kernels.hpp:33-38). Forward declared rather than
// included: kernels.hpp pulls cuda_runtime.h and cuda_fp16.h in, and this header has to compile for a plain-C++
// desk test that has neither. The .cu that launches includes kernels.hpp itself.
namespace fnx {
struct BigJob;
}  // namespace fnx

using fnx::BigJob;   // the launcher below names it unqualified, inside fnx as well

namespace fnx {

// A rank above this is not a delta worth adding: at rank 8 a row already costs eight full-width multiplies to
// compose, and the encoder that cut a wider one can send the row whole instead (design 4's cap). Kept in one place
// so the tab's fixed array, the knob's clamp and the encoder's refusal cannot disagree.
constexpr int DA_RANK_MAX = 8;

// One warp adds one output row, and a warp holds 32 lanes; a column tile is therefore 512 values wide, 16 per lane,
// so one basis read per lane per term is fully coalesced (consecutive lanes read consecutive channels).
constexpr int DA_LANES = 32;
constexpr int DA_TILE = 512;
constexpr int DA_PER_LANE = DA_TILE / DA_LANES;
constexpr int DA_THREADS = 256;      // 8 warps, so 8 output rows per block
constexpr int DA_RPB = DA_THREADS / 32;

// Both sides, always: the same arithmetic has to be callable from a kernel and from a host test, and nvcc needs
// __host__ __device__ to let a header function answer both. Nothing here is device-only - there is no shuffle and
// no shared memory in this header, only in src/delta_apply.cu.
#if defined(__CUDACC__)
#define DA_FN __host__ __device__ __forceinline__
#else
#define DA_FN inline
#endif

// What one row (one expert) has to add. `basis` points at the bank's meta row as floats, rank vectors of `chans`
// values each, in the order the encoder laid them down (src/delta_decode.hpp:88 lowrank_compose_row reads the same
// layout, which is the only reason a delta encoded by one program means the same thing here). `ok` is decided once,
// on the host, before a row is ever asked to add itself: a row that is not a low-rank delta, or whose rank or
// channels do not match the band it is standing in, or whose coefficients are not numbers, answers ok = 0 and the
// kernel keeps its hands off the output.
struct DeltaTab {
    const float* basis = nullptr;
    long long chans = 0;   // the width of one basis vector, and the highest wide index + 1 there is
    int rank = 0;
    int ok = 0;
    float coef[DA_RANK_MAX] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
};

// Step 3b-2: what an ACTIVE_CHAN_DELTA row has to add, for the same two bands and the same output.
//
// Step 2b's decoder answers an active-channel difference by writing its floats back into a whole row
// (src/delta_decode.hpp:98 active_chan_compose_row). Method C never builds that row: it adds the masked channels
// onto the GEMM's answer, which needs one thing the low-rank table does not have -- the channel each float belongs
// to. So the tier gets the mask turned inside out: `w` is the row's masked wide channels in ascending order (the
// same bits delta_decode.hpp:75 chan_get reads, in the same ascending order its active_chan_compose_row walks them
// in), and `vals` is the bank's payload row beside them. Both are the *row's own* numbers; the channel list is
// shared by every row of that bank and is uploaded once.
//
// It is a second table and a second kernel rather than a field of DeltaTab so k_delta_apply and the 3,539 symbols
// behind it keep the bytes they were compiled with (docs/step3_delta_fold_design.md 6, revised).
struct DeltaChanTab {
    const unsigned int* w = nullptr;   // masked wide channels, ascending, shared by the bank
    const float* vals = nullptr;       // the payload floats, in the same order
    long long n = 0;                   // how many of each
    int ok = 0;
};

// Step 3b': the third difference tag, and the one that carries no numbers of its own. A BITPLANE_SLICE row is a
// bit per channel of an integer split -- the same bit convention delta_decode.hpp:75 chan_get reads and its
// bitplane_apply_row moves -- and the decoder answers such a row by writing the plane back into a whole row.
// Method C again writes no row: the set channels of this band's slice contribute one number each, and that number
// is the plane's *unit*, which is the only arithmetic a bit knows (src/bank128.hpp's delta record carries it,
// beside the scale it was derived from; bank128.hpp's check() has already made the two agree).
//
// `unit` is a float rather than a scale and a plane index, because that is the one figure this arithmetic needs:
// the tile's weights are unit-or-zero, so a plane's difference is a mask and not a product. A separate table and a
// separate kernel, for the same reason as the masked half above -- the 3,539 symbols Gate B watches keep the code
// they were compiled with (docs/step3_delta_fold_design.md 0.2, revised).
struct DeltaPlaneTab {
    const unsigned char* bits = nullptr;   // one bit per wide channel of the row: the bank's payload row
    float unit = 0.f;                      // what one set bit adds, in the row's own weight units
    long long chans = 0;                   // the width the bits were cut over, so a pad bit is never read
    int ok = 0;
};

// Where one band's elements are. Two bands exist for one expert on one card, and each is one GEMM's output:
//   gate|up  rows_out = gu_e.n_out, split_at = the card's slice, one row of gu_n_in input values each
//   down     rows_out = down_e.n_out, split_at = rows_out (the up branch is never taken), ffn values each
// The wide channel of an element is then:
//   row < split_at : low_base + row * row_stride_vals + col
//   row >= split_at: up_base + (row - split_at) * row_stride_vals + col
// which is l2_naturalize.hpp:420-433 (`chans = 2*ffn*gu_n_in + dn_n_out*ffn`, gate rows, up rows, then down)
// written with the three numbers a kernel can multiply by, instead of re-derived. delta_fold.hpp's
// band_gu()/band_dn() fill these from a WideGeo and its test walks them, so nothing here is an assumption.
struct DeltaBand {
    long long rows_out = 0;
    long long split_at = 0;
    long long low_base = 0;
    long long up_base = 0;
    long long row_stride_vals = 0;
    long long ncols = 0;

    // the activation this band multiplies: f16 rows (what the prompt path keeps), or float rows for a caller that
    // has none of the half precision plumbing. The GEMM above reads the same bytes with the same strides.
    const void* x = nullptr;
    int x_f16 = 1;
    long long x_stride = 0;
    long long x_col0 = 0;

    // the output the GEMM wrote and this adds onto: float rows of out_stride
    float* out = nullptr;
    long long out_stride = 0;
};

DA_FN long long da_wide(const DeltaBand& b, long long r, long long c) {
    return (r < b.split_at) ? b.low_base + r * b.row_stride_vals + c
                            : b.up_base + (r - b.split_at) * b.row_stride_vals + c;
}

// f16 -> float, by hand. Half to float is exact, so this is a rearrangement of fields and not a rounding; writing
// it here (rather than pulling cuda_fp16.h into a header a plain-C++ test includes) is what lets the test read the
// same activation bytes the kernel reads. `__builtin_memcpy` rather than a union, so the host compiler is not
// allowed to reinterpret the result as a different type while optimizing.
DA_FN float da_h2f(unsigned short h) {
    const unsigned int sgn = (unsigned int) (h >> 15) << 31;
    const unsigned int e = (unsigned int) ((h >> 10) & 0x1Fu);
    const unsigned int f = (unsigned int) (h & 0x3FFu);
    unsigned int bits;
    if (e == 0u) {
        if (f == 0u) {
            bits = sgn;   // zero, and -0 keeps its sign
        } else {
            unsigned int mm = f;
            unsigned int sh = 0;
            while (!(mm & 0x400u)) {   // bring the leading one to bit 10: value = f * 2^-24 = 1.m * 2^(-14-sh)
                mm <<= 1;
                ++sh;
            }
            bits = sgn | ((113u - sh) << 23) | ((mm & 0x3FFu) << 13);
        }
    } else if (e == 31u) {
        bits = sgn | 0x7F800000u | (f << 13);   // inf, or a NaN (its payload trimmed, its NaN-ness kept)
    } else {
        bits = sgn | ((e + 112u) << 23) | (f << 13);
    }
    float v;
    __builtin_memcpy(&v, &bits, sizeof(v));
    return v;
}

DA_FN float da_xval(const DeltaBand& b, long long token_row, long long col) {
    if (b.x_f16)
        return da_h2f(reinterpret_cast<const unsigned short*>(b.x)[token_row * b.x_stride + b.x_col0 + col]);
    return reinterpret_cast<const float*>(b.x)[token_row * b.x_stride + b.x_col0 + col];
}

// This row's difference at one channel: the rank terms, in ascending term order, each rounded once. A coefficient of
// exactly zero is skipped rather than multiplied, which is what keeps a row whose every coefficient is zero from
// touching an output at all (and such a row answers ok = 0 above, so it is skipped twice over).
DA_FN float da_delta_at(const DeltaBand& b, const DeltaTab& t, long long r, long long c) {
    float v = 0.f;
    const long long w = da_wide(b, r, c);
    for (int j = 0; j < t.rank; ++j) {
        const float cj = t.coef[j];
        if (cj == 0.f) continue;
        v = fmaf(cj, t.basis[(long long) j * t.chans + w], v);
    }
    return v;
}

// One lane's slice of one tile: this lane's DA_PER_LANE differences, at col0, col0 + 32, col0 + 64, ... and zero
// past the band's width. col0 is this lane's own (tile base + lane), never the tile's, because a lane's columns are
// strided by 32 and a shared base would add one row's difference to another row's activation. Computed once per
// (tile, lane) and reused for every token of the job, which is allowed because a difference does not depend on the
// token -- and because da_delta_at answers the same float however many times it is asked, so hoisting it into
// registers reorders nothing.
DA_FN void da_wv_tile(const DeltaBand& b, const DeltaTab& t, long long r, long long col0, float wv[DA_PER_LANE]) {
    for (int u = 0; u < DA_PER_LANE; ++u) {
        const long long c = col0 + (long long) u * DA_LANES;
        wv[u] = (c < b.ncols) ? da_delta_at(b, t, r, c) : 0.f;
    }
}

// ------------------------------------------------------------------ the active-channel half
//
// A masked channel is named in the row's own channel space, so the first question is the same one da_wide() answers
// from the other direction: which wide channels does this band's row actually read? The answer is one half-open
// interval -- a band row covers row_stride_vals channels and the GEMM only multiplies the first ncols of them, and
// the two bands of one card never overlap (delta_fold.hpp:236 checks the tiles cover the row once, and
// tools/delta_fold_parity_test.cpp walks every channel to prove it).
DA_FN void da_chan_span(const DeltaChanTab& t, const DeltaBand& b, long long r,
                        long long& k0, long long& k1, long long& row_base) {
    k0 = 0;
    k1 = 0;
    row_base = 0;
    if (!t.w || !t.vals || t.n <= 0 || b.ncols <= 0) return;
    row_base = da_wide(b, r, 0);
    const long long hi = row_base + b.ncols;
    // `w` is ascending, so the entries this row reads are one contiguous run of it: two lower bounds, no search per
    // element and no per-row copy of a list every row of the bank shares.
    long long lo = 0, up = t.n;
    while (lo < up) {
        const long long mid = lo + (up - lo) / 2;
        if ((long long) t.w[mid] < row_base) lo = mid + 1; else up = mid;
    }
    k0 = lo;
    up = t.n;
    while (lo < up) {
        const long long mid = lo + (up - lo) / 2;
        if ((long long) t.w[mid] < hi) lo = mid + 1; else up = mid;
    }
    k1 = lo;
}

// This lane's share of one token's masked dot product: the entries lane, lane + 32, ... of that run, in ascending
// order, each fused into the accumulator. Said once here so the kernel and the host reference cannot drift into
// different orders -- with an fp32 sum, an order is a number.
DA_FN float da_chan_lane_acc(const DeltaChanTab& t, const DeltaBand& b, long long k0, long long k1, long long lane,
                             long long token_row, long long row_base) {
    float acc = 0.f;
    for (long long k = k0 + lane; k < k1; k += DA_LANES)
        acc = fmaf(t.vals[k], da_xval(b, token_row, (long long) t.w[k] - row_base), acc);
    return acc;
}

// ... and this lane's part of one token's dot product over that slice, in ascending u. A zero difference is still
// multiplied rather than skipped - fmaf(0, v, acc) is exactly acc for a finite v - but a column past the band's
// width is not read at all: the last tile of a band whose width is not a multiple of 512 would otherwise multiply
// whatever bytes happened to sit behind the activation, and on a half row those bytes can be a NaN no delta caused.
// The plane half's tile: this lane's DA_PER_LANE channels of this band's row, each its plane's unit or nothing.
// The bit convention is delta_decode.hpp's (byte c/8 at bit c%8), said again here as da_bit() because this header is
// compiled into a cubin and must not drag a host-only header with a std::vector in it along with it.
DA_FN bool da_bit(const unsigned char* bits, long long c) {
    return ((bits[c >> 3] >> (c & 7)) & 1u) != 0;
}

DA_FN void da_plane_wv_tile(const DeltaBand& b, const DeltaPlaneTab& t, long long r, long long col0,
                            float wv[DA_PER_LANE]) {
    const long long row_base = da_wide(b, r, 0);
    for (int u = 0; u < DA_PER_LANE; ++u) {
        const long long c = col0 + (long long) u * DA_LANES;
        // Past the band's width there is no activation to multiply, so the value is never used -- and past the row's
        // own width sits a pad bit nobody agreed to, so it reads as nothing instead of as somebody's left over byte.
        // The width limit belongs to the *channel* the bit stands for, not to the band's column: a plane cut over a
        // narrower row than this band reads would otherwise have its last bytes attributed to channels that were
        // never part of the row it was learned on.
        const long long chan = row_base + c;
        wv[u] = (c < b.ncols && chan < t.chans && da_bit(t.bits, chan)) ? t.unit : 0.f;
    }
}

DA_FN float da_lane_acc(const DeltaBand& b, long long token_row, long long col0, const float wv[DA_PER_LANE]) {
    float acc = 0.f;
    for (int u = 0; u < DA_PER_LANE; ++u) {
        const long long c = col0 + (long long) u * DA_LANES;
        if (c >= b.ncols) break;   // past the band's width there is no activation to multiply, on either side
        acc = fmaf(wv[u], da_xval(b, token_row, c), acc);
    }
    return acc;
}

// The 32-lane fold the kernel does with shuffles, said as a number so the host can do it too. The pairing (16, 8,
// 4, 2, 1) and the use of the values from *before* each round are what the shuffles do; da_fold_rows() below is the
// host's copy of exactly that.
DA_FN float da_xor_step(float a, float b) { return a + b; }

// ------------------------------------------------------------------ the host side of the parity test
//
// `part` is one tile's 32 lane partials. Folding it the way the shuffles do leaves every lane holding the same
// value the device leaves in lane 0, which is what a test needs to compare an output row against a kernel.
inline void da_fold_rows(float* part, int n_lanes = DA_LANES) {
    float before[DA_LANES];
    for (int o = DA_LANES / 2; o >= 1; o >>= 1) {
        for (int l = 0; l < n_lanes; ++l) before[l] = part[l];
        for (int l = 0; l < n_lanes; ++l) part[l] = da_xor_step(before[l], before[l ^ o]);
    }
}

// One output row of one token, exactly as the kernel computes it: the tiles in ascending order, each tile the lane
// fold of da_lane_acc, the tiles added in order onto what the caller already holds.
inline float da_row_token(const DeltaBand& b, const DeltaTab& t, long long r, long long token_row) {
    float total = 0.f;
    for (long long t0 = 0; t0 < b.ncols; t0 += DA_TILE) {
        float part[DA_LANES];
        for (int lane = 0; lane < DA_LANES; ++lane) {
            // one lane, one col0: the columns this lane owns are t0 + lane, + 32, + 64, ... which is what the warp
            // walks, and what da_wv_tile above hoists once per (row, lane) for the kernel.
            const long long col0 = t0 + (long long) lane;
            if (col0 >= b.ncols) {
                part[lane] = 0.f;
                continue;
            }
            float wv[DA_PER_LANE];
            da_wv_tile(b, t, r, col0, wv);
            part[lane] = da_lane_acc(b, token_row, col0, wv);
        }
        da_fold_rows(part);
        total += part[0];
    }
    return total;
}

// One output row of one token, summed in double: the oracle the accuracy figures (RMSE, cosine) are measured
// against, since neither the kernel nor the fp32 reference is the exact answer.
inline double da_row_token_f64(const DeltaBand& b, const DeltaTab& t, long long r, long long token_row) {
    double total = 0.0;
    for (long long c = 0; c < b.ncols; ++c)
        total += (double) da_delta_at(b, t, r, c) * (double) da_xval(b, token_row, c);
    return total;
}

// The same two answers for the masked half. The fp32 one walks the lanes exactly as k_delta_apply_chan does, so a
// test comparing them is comparing sums and not two different sums.
inline float da_chan_row_token(const DeltaChanTab& t, const DeltaBand& b, long long r, long long token_row) {
    long long k0 = 0, k1 = 0, row_base = 0;
    da_chan_span(t, b, r, k0, k1, row_base);
    float part[DA_LANES];
    for (int lane = 0; lane < DA_LANES; ++lane)
        part[lane] = da_chan_lane_acc(t, b, k0, k1, lane, token_row, row_base);
    da_fold_rows(part);
    return part[0];
}

inline double da_chan_row_token_f64(const DeltaChanTab& t, const DeltaBand& b, long long r, long long token_row) {
    long long k0 = 0, k1 = 0, row_base = 0;
    da_chan_span(t, b, r, k0, k1, row_base);
    double total = 0.0;
    for (long long k = k0; k < k1; ++k)
        total += (double) t.vals[k] * (double) da_xval(b, token_row, (long long) t.w[k] - row_base);
    return total;
}

// ... and the same two answers for the plane half. The fp32 one walks the same tiles, lanes and fold as
// k_delta_apply_plane, so a test comparing them compares one sum twice rather than two sums that happen to agree;
// the fp64 one is the oracle the RMSE / cosine figures are measured against, as it is for the other two halves.
inline float da_plane_row_token(const DeltaPlaneTab& t, const DeltaBand& b, long long r, long long token_row) {
    float total = 0.f;
    if (!t.ok || !t.bits) return total;
    for (long long t0 = 0; t0 < b.ncols; t0 += DA_TILE) {
        float part[DA_LANES];
        for (int lane = 0; lane < DA_LANES; ++lane) {
            const long long col0 = t0 + (long long) lane;
            if (col0 >= b.ncols) {
                part[lane] = 0.f;
                continue;
            }
            float wv[DA_PER_LANE];
            da_plane_wv_tile(b, t, r, col0, wv);
            part[lane] = da_lane_acc(b, token_row, col0, wv);
        }
        da_fold_rows(part);
        total += part[0];
    }
    return total;
}

inline double da_plane_row_token_f64(const DeltaPlaneTab& t, const DeltaBand& b, long long r, long long token_row) {
    double total = 0.0;
    if (!t.ok || !t.bits) return total;
    const long long row_base = da_wide(b, r, 0);
    for (long long c = 0; c < b.ncols; ++c) {
        const long long chan = row_base + c;
        if (chan >= t.chans || !da_bit(t.bits, chan)) continue;
        total += (double) t.unit * (double) da_xval(b, token_row, c);
    }
    return total;
}

// Launch one band's addition onto the output the band's GEMM wrote. Declared here and defined in
// src/delta_apply.cu, which is the only place a kernel of Step 3a lives: a separate translation unit is what keeps
// this out of the register budget of the decode and prefill kernels a Gate B diff is watching (design 6).
//
//   tabs  the row table for this layer already offset (row = the job's expert), one DeltaTab per expert
//   bad   one byte per row of that table: written 1 where an addition would not have produced a number
//   st    the stream. The caller uses the stream its GEMM used, so the addition cannot overtake the GEMM that
//         wrote the rows it is adding onto, and no new stream is created anywhere in Step 3 (design 4).
void delta_apply_launch(const DeltaBand& band, const DeltaTab* tabs, const BigJob* jobs, const int* njobs,
                        int njobs_cap, unsigned char* bad, void* st);

// The masked half's launch, on the same rule: the caller's stream, its job table, its mark array, and a kernel that
// takes x / w / vals / out by pointer and knows nothing about a pass. Defined in src/delta_apply.cu, next to the
// other one, so neither of them can move a register in the kernels Gate B is watching.
void delta_apply_chan_launch(const DeltaBand& band, const DeltaChanTab* tabs, const BigJob* jobs, const int* njobs,
                             int njobs_cap, unsigned char* bad, void* st);

// The plane half's launch (Step 3b'), on the same rule as the other two: the caller's stream, its job table, its
// mark array, and a kernel that takes x / bits / unit / out by pointer and knows nothing about a pass. Defined in
// src/delta_apply.cu beside them, so none of the three can move a register in a kernel Gate B is watching.
void delta_apply_plane_launch(const DeltaBand& band, const DeltaPlaneTab* tabs, const BigJob* jobs, const int* njobs,
                              int njobs_cap, unsigned char* bad, void* st);


}  // namespace fnx
