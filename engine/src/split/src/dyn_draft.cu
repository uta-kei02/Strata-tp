// Phase 11: the only kernel a dynamic draft head swap needs. dyn_draft.hpp says why the swap exists and why it needs
// nothing else; dyn_draft_core.hpp decides which rows a card should hold. This file moves them.
//
// It is a new translation unit on purpose. kernels.cu is compiled in nine parts and every kernel in it, with its
// registers and its stack, is what a captured graph runs; putting this one there would have renumbered and re-scheduled
// nothing, but it would have made the check "the kernels that were there are byte-for-byte the kernels that are there"
// harder to read. Here it is one extra name in cuobjdump's list, and nothing else moved.
#include "dyn_draft.hpp"

#include <algorithm>
#include <cstdint>

namespace fnx {
namespace dd {
namespace {

// Grid-stride over two plans of the same set of rows. The q plan moves 16-byte chunks, which is one thread per chunk
// and a whole warp on consecutive chunks of one row as long as a row is 512 bytes wide or more - 32 blocks of 16 bytes,
// so 16 blocks, so a hidden width of 512 or over. The d plan is a sixteenth of the bytes and moves four at a time; when
// a row holds an odd number of scales the last one of each row is left over, and one thread a row picks it up. Every
// index comes from n_in and the row count, so no width is written down.
//
// The three loops are deliberately not unrolled. A copy has no arithmetic to overlap, and the parallelism that hides
// its memory latency comes from the resident warps rather than from one thread juggling several chunks at once. Left
// to itself ptxas schedules this at 36 registers; asking for one chunk in flight per loop lands at 23 with no stack
// frame and no spill, which is what a helper that runs outside every captured graph should cost.
__global__ void k_gather_q8s_rows(const int8_t* __restrict__ q_src, const uint16_t* __restrict__ d_src,
                                  int8_t* __restrict__ q_dst, uint16_t* __restrict__ d_dst, const int* __restrict__ rows,
                                  int n_rows, int nq, int cpr, int nd, int dpr, int bpr) {
    const int n = gridDim.x * blockDim.x, tid = blockIdx.x * blockDim.x + threadIdx.x;
#pragma unroll 1
    for (int i = tid; i < nq; i += n) {
        const int r = i / cpr;
        ((uint4*) q_dst)[i] = ((const uint4*) q_src)[(size_t) rows[r] * cpr + (i - r * cpr)];
    }
#pragma unroll 1
    for (int i = tid; i < nd; i += n) {
        const int r = i / dpr;
        ((unsigned*) d_dst)[i] = ((const unsigned*) d_src)[(size_t) rows[r] * dpr + (i - r * dpr)];
    }
    if (bpr & 1)
#pragma unroll 1
        for (int r = tid; r < n_rows; r += n) d_dst[(size_t) r * bpr + bpr - 1] = d_src[(size_t) rows[r] * bpr + bpr - 1];
}

}  // namespace

void gather_q8s_rows(const int8_t* q_src, const uint16_t* d_src, int8_t* q_dst, uint16_t* d_dst, const int* rows_dev,
                     int n_rows, int n_in, cudaStream_t st) {
    if (n_rows <= 0) return;
    if (!q_src || !d_src || !q_dst || !d_dst || !rows_dev)
        throw std::runtime_error("dyn_draft: gathering rows needs both plans of both matrices");
    if (n_in <= 0 || n_in % 32)
        throw std::runtime_error("dyn_draft: gathering rows of a matrix " + std::to_string(n_in) +
                                 " wide needs a width that is a whole number of 32-value blocks");
    const int bpr = n_in / 32;  // blocks a row, which is also scales a row and 32 values a row
    const int cpr = bpr * 2;    // 16-byte chunks a row: bpr * 32 bytes
    const int dpr = bpr / 2;    // 4-byte chunks a row of scales
    const long long nq = (long long) n_rows * cpr, nd = (long long) n_rows * dpr;
    if (nq > INT_MAX || nd > INT_MAX)
        throw std::runtime_error("dyn_draft: " + std::to_string(n_rows) + " rows " + std::to_string(n_in) +
                                 " wide is more than one launch can carry");
    constexpr int T = 256;
    long long work = std::max(nq, nd);
    if (bpr & 1) work = std::max(work, (long long) n_rows);
    int blocks = (int) ((work + T - 1) / T);
    if (blocks > 8192) blocks = 8192;  // grid-stride: past a few thousand blocks the card is already full
    if (blocks < 1) blocks = 1;
    k_gather_q8s_rows<<<blocks, T, 0, st>>>(q_src, d_src, q_dst, d_dst, rows_dev, n_rows, (int) nq, cpr, (int) nd, dpr, bpr);
}

}  // namespace dd
}  // namespace fnx
