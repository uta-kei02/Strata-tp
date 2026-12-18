// One expert row, cut out of the model's own GGUF mapping: the layout model.cpp's expert_rows2 / expert_cols assemble
// in a VRAM slab, and the layout l2_banks.cu uses when it refills an arena row from the file -- as one function
// instead of two that have to agree.
//
// A row is the gate half, then the up half, then the down slice:
//
//   [0, half)                 rows [r0, r1) of ffn_gate_exps.weight, for one expert
//   [half, 2 * half)          the same rows of ffn_up_exps.weight
//   [gs, gs + n_out * rb_dn)  every output row of ffn_down_exps.weight, input blocks [b0, b1)
//
// with gs = 2 * half. The down part is gathered row by row because the file keeps a whole output row (every FF value)
// while one card owns only its own slice of 32-value blocks of it.
//
// CPU only: no CUDA, no allocation, and the destination buffer belongs to the caller. That is what lets a desk test
// read the bytes back, and it is what lets model.cpp fill a page-locked host block straight from the file: an expert
// the residency plan left off the cards has no use for a slab row, an upload to the card, and a copy back.
//
// Every read is checked against the mapping's own end before the first memcpy runs. A byte short here is a wrong
// expert's weight, and a byte past the end of a mapping is a fault, not a wrong number.
#ifndef SPLIT_EXPERT_FILL_HPP
#define SPLIT_EXPERT_FILL_HPP

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace fnx {
namespace expert_fill {

// What one (card, layer) can answer from one file: the three tensors' mappings, and the arithmetic that slices them
// the way the loader sliced them. Worked out once per (card, layer); fill_row() then answers any expert of it.
struct RowGeo {
    // gate | up: rows [r0, r1) of two matrices of the same type and shape, stacked per expert
    const uint8_t* g = nullptr;      // ffn_gate_exps.weight's mapping
    const uint8_t* u = nullptr;      // ffn_up_exps.weight's mapping
    size_t src_mat_gu = 0;           // one expert's whole matrix inside either of them
    size_t row_off = 0;              // r0 * one output row's bytes
    size_t half = 0;                 // (r1 - r0) * one output row's bytes: one of the two halves
    size_t gs = 0;                   // 2 * half: where the down slice starts in the destination row
    // down: every output row, input blocks [b0, b1)
    const uint8_t* d = nullptr;      // ffn_down_exps.weight's mapping
    size_t src_mat_dn = 0;           // one expert's whole matrix in the down tensor
    size_t src_row_dn = 0;           // one output row of the down tensor, whole FF width
    size_t blk_off = 0;              // b0 * the bytes of one quantization block
    size_t rb_dn = 0;                // (b1 - b0) * those bytes: this card's slice of one output row
    size_t ds = 0;                   // n_out * rb_dn
    long long n_out = 0;             // the down tensor's output rows
    long long nexp = 0;              // experts the three tensors hold
    // the ends of the three mappings: nothing below may read past one of them
    const uint8_t* g_end = nullptr;
    const uint8_t* u_end = nullptr;
    const uint8_t* d_end = nullptr;
    bool ok = false;
};

// expert `e` into dst, which must hold gs + ds bytes. False, and dst untouched, when this row is not answerable: the
// geometry was refused, the expert is one the tensors do not have, or a byte the copies would read lies outside a
// mapping. The bytes it does write are the bytes the loader's own slicing would have written for the same expert.
inline bool fill_row(const RowGeo& fg, long long e, char* dst) {
    if (!fg.ok || !dst || !fg.half || !fg.rb_dn || !fg.n_out || e < 0 || e >= fg.nexp) return false;
    if (!fg.g || !fg.u || !fg.d || !fg.g_end || !fg.u_end || !fg.d_end) return false;
    const std::size_t off_gu = (std::size_t) e * fg.src_mat_gu + fg.row_off;
    const uint8_t* g_src = fg.g + off_gu;
    const uint8_t* u_src = fg.u + off_gu;
    // the deepest byte of the gather is its last output row; the block slice never runs past a row
    const uint8_t* d_last = fg.d + (std::size_t) e * fg.src_mat_dn + (std::size_t) (fg.n_out - 1) * fg.src_row_dn +
                            fg.blk_off + fg.rb_dn;
    if (g_src + fg.half > fg.g_end || u_src + fg.half > fg.u_end || d_last > fg.d_end) return false;

    char* out = dst;
    std::memcpy(out, g_src, fg.half);
    std::memcpy(out + fg.half, u_src, fg.half);
    for (long long r = 0; r < fg.n_out; ++r)
        std::memcpy(out + fg.gs + (std::size_t) r * fg.rb_dn,
                    fg.d + (std::size_t) e * fg.src_mat_dn + (std::size_t) r * fg.src_row_dn + fg.blk_off, fg.rb_dn);
    return true;
}

// Where one expert goes at load, said once. Three loops have to agree about this and about nothing else: the count
// that sizes the page-locked block, the loop that fills that block, and (FNX_COLD_DIRECT_FILL) the pick that leaves
// cold rows out of the VRAM slab. Two owners of one row double-books the block; no owner leaves a null where a reader
// expects an address.
struct PlaceIn {
    bool resident = false;         // the residency plan keeps this expert in one of the card's VRAM pools
    bool below_immortal = false;   // its slot is one the run never re-lays, so VRAM alone answers it
    bool on_tier = false;          // FNX_L2_DIRECT_LOAD put the expert on the tier card instead, slice by slice
};

// does this expert need a page-locked host original for the run?
inline bool needs_host_copy(const PlaceIn& s) { return s.resident ? !s.below_immortal : !s.on_tier; }

// cold: neither a pool slot nor a tier row, so its only copy is the host block. Such a row is exactly what the file
// can answer without the card: no slab row, no upload, no copy back.
inline bool is_cold_row(const PlaceIn& s) { return !s.resident && !s.on_tier; }

}  // namespace expert_fill
}  // namespace fnx

#endif  // SPLIT_EXPERT_FILL_HPP
