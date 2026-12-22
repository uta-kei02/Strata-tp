// Step 3a's only kernel: k_delta_apply, the device half of the arithmetic in src/delta_apply.hpp.
//
// It is its own translation unit on purpose. Step 3a adds a term to what the prompt path's expert GEMMs answer, and
// the cheap way to do that would have been a few lines inside moe_mma.cuh - which would have put eight extra
// registers and a float pointer chase in front of every decode and prefill kernel that header compiles. Gate B
// (docs/step3_delta_fold_design.md 6) is the rule that says those kernels may not move at all, so the new arithmetic
// gets a symbol of its own and the old ones keep the code they were compiled with.
//
// What runs: one block covers 8 output rows (one warp each) of one band for one job. A warp walks the band's input
// columns in tiles of 512, 16 values per lane; per tile it composes this row's difference once (it does not depend
// on the token) and then multiplies it into each of the job's at most PF_JOB activation rows. The 32 lanes fold with
// shuffles and lane 0 adds the result onto the row the GEMM wrote.
//
// What does not run: anything that needs a tensor core. Pure fmaf, so the same source answers on sm_70 (a V100,
// which has no int8 MMA at all), on sm_75, on sm_120, and on a HIP build through the same guards the rest of the
// tree uses. Nothing here reads a quantized weight either - the base was already applied by the GEMM above this -
// so no codebook of any format is duplicated here (design 2, method C).
#include "delta_apply.hpp"

#include "kernels.hpp"   // BigJob, PF_JOB

#include <cuda_runtime.h>

namespace fnx {
namespace {

// this block's own copy of the job. load_bigjob() in moe_mma.cuh does the same thing; it is not included, because
// the header it lives in is the one thing Step 3a must not touch - a helper moving there would move the kernel that
// uses it, and Gate B would be reading a diff it did not ask for.
__device__ inline void da_load_job(BigJob& dst, const BigJob& src) {
    const int tid = threadIdx.x;
    if (tid == 0) {
        dst.w = src.w;
        dst.n = src.n;
    }
    __syncthreads();
    const int n = dst.n;
    for (int k = tid; k < n; k += DA_THREADS) {
        dst.y[k] = src.y[k];
        dst.out[k] = src.out[k];
    }
    __syncthreads();
}

__global__ void __launch_bounds__(DA_THREADS) k_delta_apply(const DeltaBand b, const DeltaTab* __restrict__ tabs,
                                                            const BigJob* __restrict__ jobs,
                                                            const int* __restrict__ njobs,
                                                            unsigned char* __restrict__ bad) {
    const int ji = blockIdx.x;
    if (ji >= *njobs) return;   // the same guard the GEMM above uses: no job, nothing of this block's to add
    __shared__ BigJob jb;
    da_load_job(jb, jobs[ji]);

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long long row = (long long) blockIdx.y * DA_RPB + warp;
    if (row >= b.rows_out) return;   // a tail of the grid: fewer rows than 8, and no warp may read past them
    const DeltaTab t = tabs[jb.w];
    if (!t.ok || !t.basis) return;   // nothing was agreed for this expert: the base's answer stands alone

    for (long long t0 = 0; t0 < b.ncols; t0 += DA_TILE) {
        const long long col0 = t0 + lane;
        float wv[DA_PER_LANE];
        da_wv_tile(b, t, row, col0, wv);
        for (int i = 0; i < jb.n; ++i) {
            float acc = da_lane_acc(b, jb.y[i], col0, wv);
#pragma unroll
            for (int o = DA_LANES / 2; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            // lane 0 holds the tile's whole contribution, in the order the host reference adds it. A value that is
            // not a number is not written at all: the base's answer stays, and the row is marked so the next plan
            // stops folding it (a difference that overflows is a broken delta, not a weight to round).
            if (lane == 0) {
                if (isfinite(acc))
                    b.out[(long long) jb.out[i] * b.out_stride + row] += acc;
                else
                    bad[jb.w] = 1;
            }
        }
    }
}

// Step 3b-2: the same shape for a difference that names channels instead of vectors. One warp per output row of one
// band; this row's masked entries are one run of the bank's ascending channel list (delta_apply.hpp's da_chan_span
// finds its two ends with two binary searches, so a step has nothing to build); lane l takes entries l, l + 32, ...
// and multiplies each into the same activation column the GEMM above it read. A run that is empty -- the bank masked
// channels this card's slice does not hold -- writes nothing at all, which is the same answer as no delta.
//
// Still pure fmaf, still no tensor core, and still nothing about a pass: the ABI is (x, w, vals, out) plus this
// layer's job table, so the same kernel answers on sm_70, sm_75, sm_120 and a HIP build, on a decode window or over
// one shared base for several sessions.
__global__ void __launch_bounds__(DA_THREADS) k_delta_apply_chan(const DeltaBand b,
                                                                 const DeltaChanTab* __restrict__ tabs,
                                                                 const BigJob* __restrict__ jobs,
                                                                 const int* __restrict__ njobs,
                                                                 unsigned char* __restrict__ bad) {
    const int ji = blockIdx.x;
    if (ji >= *njobs) return;   // the guard the other kernel uses: no job, nothing of this block's to add
    __shared__ BigJob jb;
    da_load_job(jb, jobs[ji]);

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long long row = (long long) blockIdx.y * DA_RPB + warp;
    if (row >= b.rows_out) return;
    const DeltaChanTab t = tabs[jb.w];
    if (!t.ok || !t.w || !t.vals) return;   // not an active-channel row: the base's answer stands alone
    long long k0 = 0, k1 = 0, row_base = 0;
    da_chan_span(t, b, row, k0, k1, row_base);
    if (k1 <= k0) return;

    for (int i = 0; i < jb.n; ++i) {
        float acc = da_chan_lane_acc(t, b, k0, k1, lane, jb.y[i], row_base);
#pragma unroll
        for (int o = DA_LANES / 2; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        // The same rule as the low-rank addition above: a value no float can hold is not written, and the row is
        // marked so the next plan stops folding it instead of seating a number that is not a number.
        if (lane == 0) {
            if (isfinite(acc))
                b.out[(long long) jb.out[i] * b.out_stride + row] += acc;
            else
                bad[jb.w] = 1;
        }
    }
}

// Step 3b': the same shape again, for a difference that is one plane of an integer split. One warp per output row
// of one band; this row's slice of the row's bit mask is read as the band's columns, one bit per column, and a set
// bit contributes the plane's unit times the same activation column the GEMM above it read. A row whose set bits all
// fall outside this card's slice writes nothing at all, exactly like a masked row with no masked channel here.
//
// The unit is not recomputed here from a scale and a plane index: the tier's table carries the one number this
// arithmetic needs, resolved once by delta_decode.hpp's plane_unit_of_index() from the bank's own index. Still pure
// fmaf, still no tensor core, still stateless -- (x, bits, unit, out) plus this layer's job table -- so the same
// kernel answers on sm_70, sm_75, sm_120 and on a HIP build.
__global__ void __launch_bounds__(DA_THREADS) k_delta_apply_plane(const DeltaBand b,
                                                                  const DeltaPlaneTab* __restrict__ tabs,
                                                                  const BigJob* __restrict__ jobs,
                                                                  const int* __restrict__ njobs,
                                                                  unsigned char* __restrict__ bad) {
    const int ji = blockIdx.x;
    if (ji >= *njobs) return;   // the guard the other two use: no job, nothing of this block's to add
    __shared__ BigJob jb;
    da_load_job(jb, jobs[ji]);

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long long row = (long long) blockIdx.y * DA_RPB + warp;
    if (row >= b.rows_out) return;
    const DeltaPlaneTab t = tabs[jb.w];
    if (!t.ok || !t.bits || t.chans <= 0) return;   // not a plane row: the base's answer stands alone

    for (long long t0 = 0; t0 < b.ncols; t0 += DA_TILE) {
        const long long col0 = t0 + lane;
        float wv[DA_PER_LANE];
        da_plane_wv_tile(b, t, row, col0, wv);
        for (int i = 0; i < jb.n; ++i) {
            float acc = da_lane_acc(b, jb.y[i], col0, wv);
#pragma unroll
            for (int o = DA_LANES / 2; o >= 1; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            // The promise the other two kernels make too: a value no float can hold is not written at all, and the
            // row is marked so the next plan stops folding it instead of seating a number that is not a number.
            if (lane == 0) {
                if (isfinite(acc))
                    b.out[(long long) jb.out[i] * b.out_stride + row] += acc;
                else
                    bad[jb.w] = 1;
            }
        }
    }
}

}  // namespace

void delta_apply_launch(const DeltaBand& band, const DeltaTab* tabs, const BigJob* jobs, const int* njobs,
                        int njobs_cap, unsigned char* bad, void* st) {
    if (band.rows_out <= 0 || band.ncols <= 0 || !band.x || !band.out || !tabs || !jobs || !njobs) return;
    const int gy = (int) ((band.rows_out + DA_RPB - 1) / DA_RPB);
    if (gy <= 0 || gy > 65535 || njobs_cap <= 0) return;
    k_delta_apply<<<dim3((unsigned) njobs_cap, (unsigned) gy), DA_THREADS, 0, (cudaStream_t) st>>>(
        band, tabs, jobs, njobs, bad);
}

void delta_apply_chan_launch(const DeltaBand& band, const DeltaChanTab* tabs, const BigJob* jobs, const int* njobs,
                             int njobs_cap, unsigned char* bad, void* st) {
    if (band.rows_out <= 0 || band.ncols <= 0 || !band.x || !band.out || !tabs || !jobs || !njobs) return;
    const int gy = (int) ((band.rows_out + DA_RPB - 1) / DA_RPB);
    if (gy <= 0 || gy > 65535 || njobs_cap <= 0) return;
    k_delta_apply_chan<<<dim3((unsigned) njobs_cap, (unsigned) gy), DA_THREADS, 0, (cudaStream_t) st>>>(
        band, tabs, jobs, njobs, bad);
}

void delta_apply_plane_launch(const DeltaBand& band, const DeltaPlaneTab* tabs, const BigJob* jobs, const int* njobs,
                              int njobs_cap, unsigned char* bad, void* st) {
    if (band.rows_out <= 0 || band.ncols <= 0 || !band.x || !band.out || !tabs || !jobs || !njobs) return;
    const int gy = (int) ((band.rows_out + DA_RPB - 1) / DA_RPB);
    if (gy <= 0 || gy > 65535 || njobs_cap <= 0) return;
    k_delta_apply_plane<<<dim3((unsigned) njobs_cap, (unsigned) gy), DA_THREADS, 0, (cudaStream_t) st>>>(
        band, tabs, jobs, njobs, bad);
}

}  // namespace fnx
