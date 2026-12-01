// The hyper-connection read (build_hc_mix) in one launch of H_NS * H_RG = 80 blocks' work, with two grid barriers
// (included by kernels.cu). The Q8_0 mixes run on int8 activations with dp4a, as llama.cpp's CUDA path quantizes a
// Q8_0 matmul's input to q8_1.
//   down:   block (slice s of 512 columns, row group): R' = R + bo * 2 sigmoid(inj / HC) for the slice, xs = R' * w_norm,
//           its square sums, xs as int8 per 32; partial dots of the slice for the group's rows (the down rows, then the
//           four inject rows in bf16 on xs itself). Then the block issues its up weights' loads.
//   reduce: (after the first barrier) one warp per 32 rows of lo and token: rs per stream from the slices' square sums,
//           lo = silu(rs-weighted sum of the slices' partials / HC) as int8 per 32; the inject rows likewise.
//   up:     (after the second barrier) block b = 32 columns: every stream's up row of each column . lo, then
//           mixed = mean_c xn_c * sigmoid(.), R <- R' when a write was folded in, mixed as q8_1 when asked.
// The barriers need every block of the grid resident at once: the grid is one block per SM, at most the H_BLOCKS shares
// of work there are (hc_prepare), and a card short of those SMs shares the work out in unit rows so no block carries
// twice what another does, in the same sums in the same order, so the same bits (hc_mode). Nothing else may run on the
// card during a read (the engine's second-stream branches fork after it). A barrier that waits too long sets bit 4 of err.
namespace {

// row groups of 96 rows: lo's quantization blocks (32 rows) never straddle two groups
constexpr int H_SL = 512, H_NS = D / H_SL, H_SPS = N / H_SL, H_RPG = 96;
constexpr int H_ROWS = LR + HC, H_RG = (H_ROWS + H_RPG - 1) / H_RPG;
static_assert(H_RPG % 32 == 0, "lo blocks inside a group");
constexpr int H_TPRD = 8, H_DT = (H_RPG * H_TPRD + 31) / 32 * 32, H_BLOCKS = H_NS * H_RG;
// the down weights as 16 byte words (hc_w16). H_TPRD lanes share one row and each takes every H_TPRD'th 8 byte word
// of it, so one 16 byte word covers the 8 byte word of two neighbouring lanes: a lane loads H_W16W of them, uses the
// half of its own row pattern it needs and takes the rest from the lane next door (the shuffle's partner is j ^ 1,
// which shares the row and therefore every branch test of this row). H_W16_OK is false for a shape whose 16 byte
// words cannot be walked by H_TPRD lanes side by side, or whose rows do not start on a 16 byte boundary.
constexpr int H_W16W = H_SL / 16 / H_TPRD;
constexpr bool H_W16_OK = H_TPRD % 2 == 0 && H_SL % 16 == 0 && (H_SL / 16) % H_TPRD == 0
                       && H_SL % (8 * H_TPRD) == 0 && D % 16 == 0;
// up: 32 columns per block, H_TPRU lanes per column; lane b < LR / 32 takes lo's 32-value block b
constexpr int H_UPC = 32, H_TPRU = 16, H_UB = LR / 32;
static_assert(H_BLOCKS * H_UPC == N, "one up block per down block");
static_assert(H_UPC * H_TPRU <= H_DT && H_UB <= H_TPRU, "the up lanes");
// the grid barrier's counter runs modulo hc_bar_mod(g), a multiple of the grid size g, so every barrier's g arrivals
// stay in one generation [k * g, (k + 1) * g) across the wrap
__host__ __device__ constexpr unsigned hc_bar_mod(unsigned g) { return 0xffffffffu / g * g; }

struct HcArgs {
    float* R;
    const float* bo;
    const float* inj_prev;
    const float* w_norm;
    Q8S w_down;
    Q8S w_up;
    const uint16_t* w_inj;
    float eps;
    float* mixed;
    float* inject;
    float* part;   // [H_NS][T][H_ROWS]
    float* ssp;    // [T][H_NS]: the slices' square sums
    int8_t* loq;   // [T][LR]: lo as int8 per 32
    float* lod;    // [T][LR / 32]: their scales
    unsigned* bar;       // the grid barrier's counter (modulo hc_bar_mod(grid))
    unsigned* err;       // bit 4: a barrier timed out
    block_q8_1* q8;      // mixed as q8_1 too, or null
    int8_t* tq = nullptr;   // and its split twin, or null
    float* td = nullptr;
};

__device__ __forceinline__ float rprime(const HcArgs& a, int t, int c, int i) {
    float r = a.R[(size_t) t * D + c * N + i];
    if (a.bo) r = fmaf(a.bo[(size_t) t * N + i], 2.0f * sigm(a.inj_prev[t * HC + c] / (float) HC), r);
    return r;
}

// 8 int8 weights (uint2) . 8 int8 activations (two ints)
__device__ __forceinline__ int dot8i(const uint2 w, const int2 x) { return __dp4a((int) w.y, x.y, __dp4a((int) w.x, x.x, 0)); }

// one warp quantizes one 32-value block: lane i's value v -> q[i], the block's scale -> *d (lane 0)
__device__ __forceinline__ void q8_block(float v, int8_t* q, float* d) {
    const float amax = wmax(fabsf(v));
    const float sc = amax / 127.0f;
    q[threadIdx.x & 31] = amax == 0.0f ? 0 : (int8_t) roundf(v / sc);
    if ((threadIdx.x & 31) == 0) *d = sc;
}

// every block of the grid gets here before any goes on (the counter grows by the grid size g per barrier, modulo
// hc_bar_mod(g)). The block's last thread arrives and waits until the counter has left its barrier's generation: it is
// then 1 to 2 * g - 1 past the generation's start, as no block can pass the next barrier before this one does. A fence
// waits for the thread's own loads too, and that thread loads no up weights
__device__ __forceinline__ void grid_sync(unsigned* bar, unsigned* err, unsigned g) {
    __syncthreads();
    if (threadIdx.x == blockDim.x - 1) {
        __threadfence();
        const unsigned mod = hc_bar_mod(g);
        const unsigned old = atomicInc(bar, mod - 1u), base = old - old % g;
        const long long t0 = clock64();
        for (;;) {
            const unsigned cur = *(volatile unsigned*) bar;
            if ((cur >= base ? cur - base : cur + (mod - base)) >= g) break;
            if (clock64() - t0 > 2000000000LL) {
                atomicOr(err, 4u);
                break;
            }
            __nanosleep(64);
        }
        __threadfence();
    }
    __syncthreads();
}

// rs for token k, stream c: 1 / sqrt(mean of R'^2 over the stream + eps), from the slices' square sums
__device__ __forceinline__ float rs_of(const HcArgs& a, int k, int c) {
    float v = 0.f;
    for (int ss = 0; ss < H_SPS; ++ss) v += __ldcg(a.ssp + (size_t) k * H_NS + c * H_SPS + ss);
    return rsqrtf(v / (float) N + a.eps);
}

// the up part's arrays (after the second barrier) in the down part's xs (done before the first): 16 rows fit 48 KB
template <int T> struct HcUp {
    int8_t lq[T][LR];
    float ld[T][LR / 32];
    float rs[T][HC];
    float ms[T][H_UPC];
    float gs[T][HC][H_UPC];
};

// MODE 2 shares the read's work out in unit rows instead of whole shares. The down part reads H_DBY bytes of weights for
// a row group of H_RPG rows of one slice, an up share reads H_UPYB for its H_UPC columns: so one up share is worth
// H_UDEBT down rows. Charge every block its up shares and give it the rest of that many rows, so no block's total
// strays from its neighbour's by more than a row -- a card short of H_BLOCKS SMs used to leave H_BLOCKS % grid blocks
// with two shares while the rest sat idle, and a share's rows past the last row of a read did no part of the work.
constexpr int H_DBY = H_RPG * H_SL + H_RPG * (H_SL / 32) * 2, H_UPYB = HC * H_UPC * LR + HC * H_UPC * (LR / 32) * 2;
constexpr int H_UDEBT = H_RPG * H_UPYB / H_DBY;
static_assert(H_UDEBT >= 1, "an up share is worth a row of the down part at least");
static_assert(32 % H_TPRD == 0, "a warp takes whole rows, so a part turn can skip whole warps");
__host__ __device__ constexpr int hc_min(int a, int b) { return a < b ? a : b; }
// the units of work: the row-slice pairs of the down part, plus every up shares' rows of weight
__host__ __device__ constexpr int hc_tot(int rows) { return rows * H_NS + H_UDEBT * H_BLOCKS; }
// block b of a grid of grid: the up shares it takes, and their running total before it (round-robin, as the up part
// walks them)
__host__ __device__ constexpr int hc_ups(int grid, int b) { return H_BLOCKS / grid + (b < H_BLOCKS % grid ? 1 : 0); }
__host__ __device__ constexpr int hc_ups0(int grid, int b) {
    return (H_BLOCKS / grid) * b + (b < H_BLOCKS % grid ? b : H_BLOCKS % grid);
}
__host__ __device__ constexpr int hc_quota(int grid, int rows, int b) {
    const int extra = hc_tot(rows) % grid;
    return hc_tot(rows) / grid + (b < extra ? 1 : 0) - H_UDEBT * hc_ups(grid, b);
}
// the blocks first row: the running total of the quotas before it, so the quotas tile the down part exactly
__host__ __device__ constexpr int hc_flat0(int grid, int rows, int b) {
    const int extra = hc_tot(rows) % grid;
    return (hc_tot(rows) / grid) * b + (b < extra ? b : extra) - H_UDEBT * hc_ups0(grid, b);
}
// Usable only when no block is left with rows of negative weight and the quotas end exactly at the last row. Both row
// counts: a read with the inject weights has H_ROWS, one without LR. Checked once per card, at the grid hc_prepare set.
inline bool hc_plan_ok(int grid) {
    if (grid < 1 || grid > H_BLOCKS) return false;
    for (const int rows : {LR, H_ROWS}) {
        for (int b = 0; b < grid; ++b)
            if (hc_quota(grid, rows, b) < 0) return false;
        if (hc_flat0(grid, rows, grid) != rows * H_NS) return false;
    }
    return true;
}
// FNX_HC_ONEWAVE=0 (the default) keeps the shares whole (MODE 1, and MODE 0 when the grid is H_BLOCKS); 1 takes the
// unit-row plan whenever it holds. A window measurement says the flat plan is the slower one, and the two loops say
// why: up still goes round the shares (H_UPC is pinned at one q8_1 block wide, so on a grid under H_BLOCKS the extra
// shares are still whole turns either way), while hc_quota charges each block its up shares by taking H_UDEBT rows off
// its down part - so what the barrier moved off down is back on up, the blocks left over H_RPG pay for it in extra
// turns, and the flat plan cost hc_ffn 0.17 ms and attn_gdn 0.16 ms more a window. The plan stays a flag for the A/B.
// thread_local: two cards of different SM counts each keep their own answer, and a card's grid never changes after
// hc_prepare
inline int hc_mode(int grid) {
    static const int on = [] {
        const long long v = env_int("FNX_HC_ONEWAVE", 0);
        if (v < 0 || v > 1)
            throw std::runtime_error("FNX_HC_ONEWAVE: 0 (the shares whole) or 1 (the flat "
                                     "one-wave plan), got " + std::to_string(v));
        return (int) v;
    }();
    static thread_local int seen_grid = -1, seen_mode = 0;
    if (seen_grid != grid) {
        seen_grid = grid;
        seen_mode = on == 1 && hc_plan_ok(grid) ? 2 : (grid < H_BLOCKS ? 1 : 0);
    }
    return seen_mode;
}

// P9-a: FNX_HC_W16 takes the down weights in 16 byte words instead of 8 byte ones. A lane's H_W16W loads cover half
// the 8 byte words it has always multiplied; the other half sits inside the words the lane next door loaded, and one
// shuffle per load moves it across. The seam partner is lane j ^ 1, which shares this lane's row and therefore every
// branch test of this row, so the shuffle never asks a lane that took the inject rows or skipped the group. Each lane
// multiplies the same bytes, with the same scales, in the same order, so the partials and the bits do not move: only
// the load count per lane halves (the bytes of a row were already inside 64 byte sectors, so this buys issue slots,
// not sectors). Default 0 keeps the 8 byte loads exactly as they have always been, and the launch of either path is
// one kernel of the same grid, so the graph and the barriers are as they were.
// The knob is read once, like hc_mode's; alignment is tested per launch, so weights that do not start on a 16 byte
// boundary keep the old path - the same bits either way, so each card may pick its own without a cross-card rule.
inline bool hc_w16(const void* q) {
    static const int on = [] {
        const long long v = env_int("FNX_HC_W16", 0);
        if (v < 0 || v > 1)
            throw std::runtime_error("FNX_HC_W16: 0 (the 8 byte down weight loads this kernel has always used) "
                                     "or 1 (the 16 byte ones, whose other half crosses one shuffle), got "
                                     + std::to_string(v));
        return (int) v;
    }();
    return on != 0 && H_W16_OK && ((size_t) q & 15u) == 0;
}

// ONE: one grid barrier instead of two: after it every block makes the whole of lo itself (the same sums in the same
// order, so the same bits) from the slices' partials in L2, and block 0 the inject rows; ~T * 77 KB of L2 reads a block,
// so for small windows only
// MODE: 0 the grid is H_BLOCKS, one share per block and no loop over shares (a register cheaper); 1 a short grid takes
// the shares whole, block b the shares b + k * grid; 2 the same work shared out in unit rows (hc_quota / hc_flat0) so no
// block ends up with twice the rows of its neighbour, up's shares paid for by taking H_UDEBT rows off every block's down
// part. All of them keep every sum exactly as it was, and 0 and 1 fold away the plan.
// W16: the down weights as 16 byte words (hc_w16). false is the path every build until now has run, byte for byte.
template <int T, bool ONE, int MODE, bool W16>
__global__ void __launch_bounds__(H_DT, 1) k_hc(HcArgs a) {
    static_assert(sizeof(HcUp<T>) <= sizeof(float) * T * H_SL && LR % 16 == 0, "the up part's arrays inside xs, aligned");
    __shared__ __align__(16) float xs[T][H_SL];
    __shared__ __align__(16) int8_t xq[T][H_SL];
    __shared__ float xd[T][H_SL / 32];
    __shared__ float red[T][H_DT / 32];
    HcUp<T>& up = *reinterpret_cast<HcUp<T>*>(&xs[0][0]);
    auto& lq = up.lq;
    auto& ld = up.ld;
    auto& rs = up.rs;
    auto& ms = up.ms;
    auto& gs = up.gs;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const unsigned grid = MODE == 0 ? (unsigned) H_BLOCKS : gridDim.x;
    const int nrows = a.w_inj ? H_ROWS : LR;
    // ---------------- down. MODE 0 / 1: the block's shares vb = blockIdx.x + k * grid, one row group of one slice each.
    // MODE 2: the rows of every slice counted flat (flat = slice * nrows + row), block b the rows hc_flat0 up to
    // + quota - 1, a turn at a time. A turn never runs past the end of its slice, so the turn that starts one builds xs
    // for it and the turns that stay inside it reuse what that turn built.
    int vb = blockIdx.x, prev_s = -1, quota = 0, flat = 0;
    if constexpr (MODE == 2)
        quota = hc_quota((int) grid, nrows, (int) blockIdx.x), flat = hc_flat0((int) grid, nrows, (int) blockIdx.x);
    for (int turn = 0;; ++turn) {
    if constexpr (MODE >= 2) {
        if (quota <= 0) break;
    } else if (vb >= H_BLOCKS) break;
    const int s = MODE >= 2 ? flat / nrows : vb / H_RG;
    const int row0 = MODE >= 2 ? flat - s * nrows : (vb % H_RG) * H_RPG;
    const int n = MODE >= 2 ? hc_min(hc_min(quota, H_RPG), nrows - row0) : H_RPG;
    const bool build = MODE < 2 || s != prev_s;    // xs depends on the slice alone: the turns inside one share it
    const bool first = row0 == 0;                  // one turn per slice owns its row 0, and with it the square sums
    if (build && turn) __syncthreads();            // the last turn's dots are done with xs / xq / xd
    const int col0 = s * H_SL, c = col0 / N, i0 = col0 - c * N;
    // thread t < H_SL takes column t of every row, the rows' loads side by side (a row at a time, each cost a memory
    // latency: T of them on the turns that own a slice's first row, which the others then waited for at the barrier)
    static_assert(H_SL <= H_DT, "a thread per column");
    if (build) {
        float r[T];
        if (t < H_SL) {
            const float wn = a.w_norm[col0 + t];
#pragma unroll
            for (int k = 0; k < T; ++k) r[k] = rprime(a, k, c, i0 + t);
#pragma unroll
            for (int k = 0; k < T; ++k) xs[k][t] = r[k] * wn;
        }
        if (first) {
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float v = wsum(t < H_SL ? r[k] * r[k] : 0.f);
                if (lane == 0) red[k][warp] = v;
            }
        }
        __syncthreads();
        if (first && t < T) {
            float v = 0.f;
            for (int w = 0; w < H_DT / 32; ++w) v += red[t][w];
            a.ssp[(size_t) t * H_NS + s] = v;
        }
        for (int q = warp; q < T * (H_SL / 32); q += H_DT / 32) {
            const int k = q / (H_SL / 32), blk = q % (H_SL / 32);
            q8_block(xs[k][blk * 32 + lane], &xq[k][blk * 32], &xd[k][blk]);
        }
        __syncthreads();
    }
    {
        constexpr int NQ = H_SL / 8 / H_TPRD;
        const int j = t % H_TPRD, row = row0 + t / H_TPRD;
        const bool live = t / H_TPRD < n && row < nrows;
        const int rr = live ? row : 0;
        // MODE 2's last turn of a slice can be short of a row group: a warp of 32 / H_TPRD whole rows whose first row
        // falls past the turn has nothing to store at all, so skip it whole (the shuffles below need every lane of a
        // warp that does run, which is why a partly live warp runs its rows too and loses them to the live test)
        const bool warp_live = warp * (32 / H_TPRD) < n;
        // the thread's weights to registers, then one pass per row t (rolled: unrolled over T the kernel is tens of KB
        // of code, fetched cold at every launch)
        if (warp_live && rr < LR) {
            const uint16_t* wd = a.w_down.d + ((size_t) rr * D + col0) / 32;
            uint2 u[NQ];
            float sc[NQ];
            if constexpr (W16) {
                static_assert(NQ == 2 * H_W16W, "one 16 byte word carries the 8 byte word of two lanes");
                const uint4* w4 = reinterpret_cast<const uint4*>(a.w_down.q + (size_t) rr * D + col0);
#pragma unroll
                for (int m = 0; m < H_W16W; ++m) {
                    // lane j's own words: m * H_TPRD + j / 2, and for the odd lanes the far half of that stride. The
                    // eight lanes of a row then read 8m .. 8m + 7, one 16 byte word each: a whole cache line wide.
                    const uint4 v = __ldg(w4 + m * H_TPRD + (j >> 1) + (j & 1) * (H_TPRD / 2));
                    sc[2 * m] = f16(__ldg(wd + (2 * m * H_TPRD + j) / 4));
                    sc[2 * m + 1] = f16(__ldg(wd + ((2 * m + 1) * H_TPRD + j) / 4));
                    const unsigned long long lo = (unsigned long long) v.x | ((unsigned long long) v.y << 32);
                    const unsigned long long hi = (unsigned long long) v.z | ((unsigned long long) v.w << 32);
                    // The half the lane across the seam is short of: an even lane owns u[2m] in its own word and
                    // needs its u[2m + 1] out of the odd lane's low half, an odd lane owns u[2m + 1] and needs its
                    // u[2m] out of the even lane's high half - so the even lane hands over its high half and the odd
                    // lane its low one, and what comes back is the half this lane is missing in both cases.
                    const unsigned long long got = __shfl_xor_sync(0xffffffffu, (j & 1) ? lo : hi, 1);
                    u[2 * m] = (j & 1) ? make_uint2((unsigned) got, (unsigned) (got >> 32)) : make_uint2(v.x, v.y);
                    u[2 * m + 1] = (j & 1) ? make_uint2(v.z, v.w) : make_uint2((unsigned) got, (unsigned) (got >> 32));
                }
            } else {
                const uint2* w2 = reinterpret_cast<const uint2*>(a.w_down.q + (size_t) rr * D + col0);
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    u[q] = __ldg(w2 + q * H_TPRD + j);
                    sc[q] = f16(__ldg(wd + (q * H_TPRD + j) / 4));
                }
            }
#pragma unroll 1
            for (int k = 0; k < T; ++k) {
                float acc = 0.f;
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const int ch = q * H_TPRD + j;
                    acc = fmaf(sc[q] * xd[k][ch / 4], (float) dot8i(u[q], *reinterpret_cast<const int2*>(&xq[k][ch * 8])), acc);
                }
                for (int o = 1; o < H_TPRD; o <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                if (live && j == 0) a.part[((size_t) s * T + k) * H_ROWS + row] = acc;
            }
        } else if (warp_live) {
            const uint4* w4 = reinterpret_cast<const uint4*>(a.w_inj + (size_t) (rr - LR) * D + col0);
            uint4 u[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) u[q] = __ldg(w4 + q * H_TPRD + j);
#pragma unroll 1
            for (int k = 0; k < T; ++k) {
                float acc = 0.f;
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const int ch = q * H_TPRD + j;
                    const uint16_t* hh = reinterpret_cast<const uint16_t*>(&u[q]);
                    const float4 x0 = *reinterpret_cast<const float4*>(&xs[k][ch * 8]);
                    const float4 x1 = *reinterpret_cast<const float4*>(&xs[k][ch * 8 + 4]);
                    acc += bf(hh[0]) * x0.x + bf(hh[1]) * x0.y + bf(hh[2]) * x0.z + bf(hh[3]) * x0.w + bf(hh[4]) * x1.x +
                           bf(hh[5]) * x1.y + bf(hh[6]) * x1.z + bf(hh[7]) * x1.w;
                }
                for (int o = 1; o < H_TPRD; o <<= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
                if (live && j == 0) a.part[((size_t) s * T + k) * H_ROWS + row] = acc;
            }
        }
    }
    if constexpr (MODE >= 2) {
        prev_s = s;
        flat += n, quota -= n;
    } else vb += (int) grid;
    }
    // the up weights of share vb's 32 columns: lane uj < H_UB of column udd takes block uj of each stream's row. The
    // block's first share's are in flight through the reduction (nothing reads them before the barrier, so nothing
    // waits for them); a later share's load after the last share's up part
    const int uj = t % H_TPRU, udd = t / H_TPRU;
    const bool ulive = t < H_UPC * H_TPRU && uj < H_UB;
    static_assert(H_UPC * H_TPRU < H_DT, "the block's last thread has no up lane (it runs the grid barrier)");
    uint4 wq[HC][2] = {};
    uint16_t wsh[HC] = {};
    const auto load_up = [&](int vb) {
        if (ulive)
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                const size_t urow = (size_t) cc * N + vb * H_UPC + udd;
                const uint4* wp = reinterpret_cast<const uint4*>(a.w_up.q + urow * LR + uj * 32);
                wq[cc][0] = __ldg(wp);
                wq[cc][1] = __ldg(wp + 1);
                wsh[cc] = __ldg(a.w_up.d + urow * (LR / 32) + uj);
            }
    };
    load_up(blockIdx.x);
    grid_sync(a.bar, a.err, grid);
    if constexpr (ONE) {
        // ---------------- reduce, in every block: rs, then lo per (token k, lo block b) a warp into lq / ld
        if (t < T * HC) rs[t / HC][t % HC] = rs_of(a, t / HC, t % HC);
        __syncthreads();
        for (int it = warp; it < T * (LR / 32); it += H_DT / 32) {
            const int k = it / (LR / 32), r = (it % (LR / 32)) * 32 + lane;
            float pv[H_NS];
#pragma unroll
            for (int q = 0; q < H_NS; ++q) pv[q] = __ldcg(a.part + ((size_t) q * T + k) * H_ROWS + r);
            float sum = 0.f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.f;
#pragma unroll
                for (int ss = 0; ss < H_SPS; ++ss) p += pv[cc * H_SPS + ss];
                sum = fmaf(rs[k][cc], p, sum);
            }
            q8_block(silu_(sum / (float) HC), &lq[k][r & ~31], &ld[k][r / 32]);
        }
        if (blockIdx.x == 0 && a.w_inj && warp < T && lane < HC) {
            const int k = warp, r = LR + lane;
            float pv[H_NS];
#pragma unroll
            for (int q = 0; q < H_NS; ++q) pv[q] = __ldcg(a.part + ((size_t) q * T + k) * H_ROWS + r);
            float sum = 0.f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.f;
#pragma unroll
                for (int ss = 0; ss < H_SPS; ++ss) p += pv[cc * H_SPS + ss];
                sum = fmaf(rs[k][cc], p, sum);
            }
            a.inject[k * HC + lane] = sum;
        }
        __syncthreads();
    } else {
    // ---------------- reduce: item (token k, lo block b) per warp, then each token's inject rows
    {
        constexpr int ITEMS = T * (LR / 32) + T;
        for (int it = blockIdx.x * (H_DT / 32) + warp; it < ITEMS; it += grid * (H_DT / 32)) {
            const bool inj_item = it >= T * (LR / 32);
            const int k = inj_item ? it - T * (LR / 32) : it / (LR / 32);
            // every lane runs the same path (q8_block shuffles across the warp); only an inject item's first HC lanes
            // have a row
            const bool active = !inj_item || (a.w_inj && lane < HC);
            const int r = !active ? 0 : inj_item ? LR + lane : (it % (LR / 32)) * 32 + lane;
            float pv[H_NS];
#pragma unroll
            for (int q = 0; q < H_NS; ++q) pv[q] = __ldcg(a.part + ((size_t) q * T + k) * H_ROWS + r);
            float sum = 0.f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) {
                float p = 0.f;
#pragma unroll
                for (int ss = 0; ss < H_SPS; ++ss) p += pv[cc * H_SPS + ss];
                sum = fmaf(rs_of(a, k, cc), p, sum);
            }
            if (inj_item) {
                if (active) a.inject[k * HC + lane] = sum;
            } else q8_block(silu_(sum / (float) HC), a.loq + k * LR + (r & ~31), a.lod + k * (LR / 32) + r / 32);
        }
    }
    grid_sync(a.bar, a.err, grid);
    // ---------------- up
    if (t < T * HC) rs[t / HC][t % HC] = rs_of(a, t / HC, t % HC);
    for (int e = t; e < T * LR / 4; e += H_DT) reinterpret_cast<int*>(&lq[0][0])[e] = __ldcg(reinterpret_cast<const int*>(a.loq) + e);
    for (int e = t; e < T * (LR / 32); e += H_DT) ld[e / (LR / 32)][e % (LR / 32)] = __ldcg(a.lod + e);
    __syncthreads();
    }
    // ---------------- up, share vb = 32 columns b
    vb = blockIdx.x;
    do {
    if (vb != blockIdx.x) {
        __syncthreads();   // the last share is done with gs / ms
        load_up(vb);
    }
    float wsc[HC];
#pragma unroll
    for (int cc = 0; cc < HC; ++cc) wsc[cc] = ulive ? f16(wsh[cc]) : 0.f;
    // one pass per row k, rolled (see the down part): the lane's block of lo against its block of each stream's row
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        const int4* xp = reinterpret_cast<const int4*>(&lq[k][(ulive ? uj : 0) * 32]);
        const int4 x0 = xp[0], x1 = xp[1];
        const float dl = ld[k][ulive ? uj : 0];
        float acc[HC];
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
            const uint4 w0 = wq[cc][0], w1 = wq[cc][1];
            int sacc = __dp4a((int) w0.x, x0.x, 0);
            sacc = __dp4a((int) w0.y, x0.y, sacc);
            sacc = __dp4a((int) w0.z, x0.z, sacc);
            sacc = __dp4a((int) w0.w, x0.w, sacc);
            sacc = __dp4a((int) w1.x, x1.x, sacc);
            sacc = __dp4a((int) w1.y, x1.y, sacc);
            sacc = __dp4a((int) w1.z, x1.z, sacc);
            sacc = __dp4a((int) w1.w, x1.w, sacc);
            acc[cc] = wsc[cc] * dl * (float) sacc;
        }
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) {
#pragma unroll
            for (int o = 1; o < H_TPRU; o <<= 1) acc[cc] += __shfl_xor_sync(0xffffffffu, acc[cc], o);
            if (t < H_UPC * H_TPRU && uj == 0) gs[k][cc][udd] = acc[cc];   // the sigmoid below, once per element on
        }                                                                      // every lane (here a warp issued it for 2)
    }
    __syncthreads();
    // item (k, c, col): this block's 32 columns of stream c, row k, coalesced along the columns
    const int b = vb;
    for (int e = t; e < T * HC * H_UPC; e += H_DT) {
        const int col = e % H_UPC, cc = (e / H_UPC) % HC, k = e / (H_UPC * HC), dc = b * H_UPC + col;
        const float rv = rprime(a, k, cc, dc);
        if (a.bo) a.R[(size_t) k * D + cc * N + dc] = rv;
        gs[k][cc][col] = sigm(gs[k][cc][col]) * (rv * a.w_norm[cc * N + dc] * rs[k][cc]);
    }
    __syncthreads();
    for (int e = t; e < T * H_UPC; e += H_DT) {
        const int col = e % H_UPC, k = e / H_UPC;
        const float sum = (gs[k][0][col] + gs[k][1][col] + gs[k][2][col] + gs[k][3][col]) / (float) HC;
        a.mixed[(size_t) k * N + b * H_UPC + col] = sum;
        ms[k][col] = sum;
    }
    if (!a.q8) continue;
    __syncthreads();
    static_assert(H_UPC == 32, "one q8_1 block per token per up block");
    if (warp < T) {
        const float xi = ms[warp][lane];
        const float amax = wmax(fabsf(xi)), sm = wsum(xi);
        const float dq = amax / 127.0f;
        block_q8_1& yq = a.q8[(size_t) warp * (N / 32) + b];
        const int8_t qv = amax == 0.0f ? 0 : (int8_t) roundf(xi / dq);
        yq.qs[lane] = qv;
        if (lane == 0) yq.ds = make_half2(__float2half(dq), __float2half(sm));
        if (a.tq) {
            a.tq[(size_t) warp * N + b * 32 + lane] = qv;
            if (lane == 0) a.td[(size_t) warp * (N / 32) + b] = __half2float(__float2half(dq));
        }
    }
    } while (MODE != 0 && (vb += grid) < H_BLOCKS);
}

// the shape of one read: mode picks how the shares are split (hc_mode), ONE the barrier count, W16 the weight loads.
// Exactly one kernel goes on the stream either way, on the grid hc_prepare captured, so the graph and the barriers are
// the graph and the barriers they were.
template <int T, bool ONE, bool W16> void hc_wave(const HcArgs& a, cudaStream_t st, int grid, int mode) {
    if (mode == 2) k_hc<T, ONE, 2, W16><<<grid, H_DT, 0, st>>>(a);
    else if (mode == 1) k_hc<T, ONE, 1, W16><<<grid, H_DT, 0, st>>>(a);
    else k_hc<T, ONE, 0, W16><<<grid, H_DT, 0, st>>>(a);
}

// one: k_hc's one-barrier form (built for windows of up to 8 rows); grid: the card's, from hc_prepare
template <int T> void hc_launch(const HcArgs& a, cudaStream_t st, bool one, int grid) {
    const int mode = hc_mode(grid);
    // Two rows through eight: the windows a decode spends its time in, and the only ones a 16 byte form of this
    // kernel is built for. At one row nothing is left in the registers for the half of the word that comes back over
    // the seam, so the kernel pays for it in local memory (measured STACK 8, where the 8 byte form has none); from 9
    // rows up it pays for its registers that way already. Neither end builds a second form of itself at all.
    if constexpr (T >= 2 && T <= 8) {
        const bool w16 = hc_w16(a.w_down.q);
        if (one) {
            if (w16) hc_wave<T, true, true>(a, st, grid, mode);
            else hc_wave<T, true, false>(a, st, grid, mode);
            return;
        }
        if (w16) hc_wave<T, false, true>(a, st, grid, mode);
        else hc_wave<T, false, false>(a, st, grid, mode);
    } else if constexpr (T <= 8) {
        if (one) hc_wave<T, true, false>(a, st, grid, mode);
        else hc_wave<T, false, false>(a, st, grid, mode);
    } else {
        // from 9 rows up this kernel already pays for its registers with local memory, so it keeps the 8 byte loads it
        // has always had and no second form of it is built at all
        hc_wave<T, false, false>(a, st, grid, mode);
    }
}

}  // namespace
