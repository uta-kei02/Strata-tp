// The routed experts in three launches (included by kernels.cu, after k_mmvq's helpers):
//   router + route: the logits, top-10 per token, their weights, and the job list (one job per distinct expert);
//   gate|up: every job's stacked [gate; up] rows for its tokens;
//   down: each block makes its job's silu(gate) * up rows as q8_1 in shared memory, then the down rows.
// Output rows: pair t*TOPK+k. The shared expert runs beside them as dense launches into rows T*TOPK+t; the weighted
// sum happens in the ring.
namespace {

// The router and the routing in one launch. logits rows of NEXP + 1: the router's, then the shared expert's gate,
// a warp per row. The last block to finish selects each token's top 10 by logit (softmax is monotonic; ties: the lower
// index), a warp per token, the weights the selected softmax renormalized (exp(l - l_max) over the ten), and builds
// the jobs; with an ExpertCache (ec.n_slots) its first warp then plans the layer's slots (cache_plan).
constexpr int RR_THREADS = 256, RR_WPR = 2, RR_ROWS = RR_THREADS / 32 / RR_WPR;   // two warps per logit row

// one warp: the layer's jobs whose experts are in a slot keep it (ref 2: not to be taken); each other one takes the
// slot of the layer's pool that the pool's CLOCK hand reaches first with ref 0 (a ref 1 it passes drops to 0), its old
// expert pointing back at RAM. The hand goes round the pool's slots past its lent ones. list: how many took a slot,
// then their ids
template <int T>
__device__ void cache_plan(const Job* jobs, int nj, int layer, const ExpertCache& ec, int* list) {
    const int lane = threadIdx.x & 31, base = layer * NEXP, p = ec.pool_of[layer], lent = ec.lent[p];
    if (ec.arena_full && (p != ec.arena_pool || lent == 0)) {
        if (lane == 0) list[0] = 0;
        return;
    }
    // FNX_SWAP_THRESH lands in ec.lent[EC_POOLS + 1] (model.cpp) and still is not read here. The gravity plan below
    // keeps five bars of its own: promote at score 255, and stand down while the coldest victim is still at its bar
    // (64 unless the knob says otherwise). Those five now travel in the struct, model.cpp having read the knobs into
    // it, and each one's default is the literal that used to stand here - unset, the plan lists the same slots in the
    // same order, byte for byte. The threshold remains unread on purpose, so a tuning knob is never mistaken for
    // behavior (docs: not in effect).
    const int swap_cap = ec.lent[EC_POOLS + 2];
    int* freq = ec.slot_of + NL * NEXP;

    const int s0 = max(ec.hand[p], ec.s0[p] + lent), n = (ec.s0[p] + ec.n[p]) - s0;
    if (n <= 0) {
        if (lane == 0) list[0] = 0;
        return;
    }

    // 1. 全体減衰: 1/8減衰 (freq -= max(1, freq >> 3)) で一時休止中の現役1軍が即座に0へ落ちるのを防ぐ
    for (int x = lane; x < NEXP; x += 32) {
        const int gx = base + x;
        const int f = freq[gx];
        if (f > 0) freq[gx] = f - max(1, f >> 3);
    }
    __syncwarp();

    // 2. 層あたり64B (NEXP/8 byte = uint32_t x 16) のビットフラグ連続発火フィルタ（未発火エキスパートへのつられ加算ゼロ）
    __device__ static uint32_t win_mask[NL][16];
    __shared__ uint32_t step_mask[16];

    if (lane < 16) step_mask[lane] = 0u;
    __syncwarp();

    // 単発発火は +grav_base、前ステップの64Bマスクにも居た連続発火は +grav_streak（既定 80 / 60 なので 3連続で
    // 80->210->255 到達）。2 つの bar は ec 越し（model.cpp が env を読み、既定は以前の literals と同一）。
    const int base_grav = ec.grav_base;
    const int streak_bonus = ec.grav_streak;

    // job に重複が無い（1 job = 1 distinct expert、kernels.hpp の Job は job ごとに 1 個）ので、job を warp で
    // 分担してもどの lane も触る cell（freq[g] と ec.ref[s]）は重複しない。重なるのは step_mask の共有 word だけ
    // なのでそこだけ atomic な OR にする（ビットの集合は交換可能 = 1 thread 直列版と同一の mask が出来る）。
    for (int j = lane; j < nj; j += 32) {
        const int w = jobs[j].w;
        if (w >= 0 && w < NEXP) {
            const int g = base + w;
            const int s = ec.slot_of[g];
            if (s >= s0) ec.ref[s] = 2; // 今ステップで使用中の1軍をロック
            const uint32_t w_word = win_mask[layer][w >> 5];
            const int add_g = ((w_word >> (w & 31)) & 1u) ? (base_grav + streak_bonus) : base_grav;
            freq[g] = min(255, freq[g] + add_g);
            atomicOr(&step_mask[w >> 5], (uint32_t) (1u << (w & 31)));
        }
    }
    __syncwarp();

    // 直近ステップの発火ビットマスク(64B)で上書き更新（OR累積による512bit飽和を防止）
    if (lane < 16) {
        win_mask[layer][lane] = step_mask[lane];
    }
    __syncwarp();

    // 3. スコア255到達エキスパートの昇格（現役1軍の保護壁: 使用中 ref==2 を除外し、min_sc < 64 の冷えた枠のみ入れ替え）
    // FNX_SWAP_EPOCH (swap_epoch.hpp): 昇格だけを「節」へまとめる 1 word を cache 越しに読む。host の 1 人の
    // controller が window ごとに決め（engine_common.cu）、値の変わった境界だけで graph の手前・同じ stream から
    // 送るので、plan は capture のときにこの値を知らない。0 の window は 1 軍を 1 人も動かさない = 上の減衰と
    // 使用中ロック（ref 2）と下の再ロック（ref 1）は cache 自身の帳簿なので flag から独立に毎回走り、list には
    // 「動かす者無し」(list[0] = 0、k が 1 回も進まない) だけが残る。その list を読む copy（layer 内の 1 本と末尾の
    // 遅延 copy）は 1 byte も動かさず link も待たない。flag を持たない cache（prefill など）は 1 も変わらず従来
    // のとおり毎 window 昇格する。
    const int go = (ec.promote_go == nullptr) ? 1 : ec.promote_go[0];
    const int cap = go ? ((swap_cap > 0) ? swap_cap : 1) : 0;
    int k = 0;
    // 昇格候補を先に「1 job = 1 bit」の bitmask へ絞る（candidate 1 件ごとに枠を全部見るので、候補落としの 1 周は
    // 安い）。事前絞り込みが 1 thread 直列版と同じ集合になる根拠: 下の入れ替えで freq は 255 から下がる方向にだけ
    // 動く（昇格した新1軍は 192、追い出された元1軍は 32 のうえ、追い出した expert は slot_of が -1 になるが freq が
    // 32 なのでどのみち 255 の壁を越えない）。だからこの周で 255 に届かなかった job が後から候補へ戻る事は無く、
    // job に重複が無い以上 1 つの job が 2 度昇格する事も無い。
    constexpr int QW = (MAXT * TOPK + 31) / 32;
    static_assert(MAXT * TOPK <= QW * 32, "one bit per pick, and the picks a window can make");
    __shared__ unsigned qual[QW];
    for (int q = lane; q < QW; q += 32) qual[q] = 0u;
    __syncwarp();
    for (int j = lane; j < nj; j += 32) {
        const int g = base + jobs[j].w;
        if (ec.slot_of[g] >= 0) continue;
        if (freq[g] < 255) continue;
        // FNX_L2_DROP_HOST: an expert that gave its RAM copy back lives only in the tier's arena, and this plan
        // is what k_cache_copy reads (kernels.cu:1822) - so with no original it cannot be promoted to the first
        // tier. The tier answers it instead, which is the same answer.
        if (!ec.host_gu[g] || !ec.host_dn[g]) continue;
        atomicOr(&qual[j >> 5], 1u << (j & 31));
    }
    __syncwarp();
    // 候補は若い job 番号から順に（直列版と同じ順）処理し、枠の探索だけ 32 lane に配る。
#pragma unroll 1
    for (int j = -1; k < cap;) {
        for (++j; j < nj; ++j)
            if ((qual[j >> 5] >> (j & 31)) & 1u) break;
        if (j >= nj) break;
        const int g = base + jobs[j].w;
        int victim = -1;
        int min_sc = 999999;
        for (int i = lane; i < n; i += 32) {
            const int cand = s0 + i;
            if (ec.ref[cand] == 2) continue; // 今ステップでHITしている現役1軍は絶対に追い出さない
            const int co = ec.owner[cand];
            if (co == -2) continue;
            const char* cat = ec.pool[p] + (size_t) (cand - ec.s0[p]) * ec.slot_bytes[p];
            if (co >= 0 && ec.host_gu[co] == cat) continue;
            const int sc = (co < 0) ? -1 : (int) freq[co];
            if (sc < min_sc) {
                min_sc = sc;
                victim = cand;
            }
        }
        // 「最小スコア、同スコアなら枠番号が若い」を warp reduce で集める。直列版は枠を昇順に歩いて厳密に小さい
        // 物だけを採るので、これも大域最小かつ最も若い枠番号を選ぶ = 同じ victim を選ぶ。
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const int osc = __shfl_xor_sync(0xffffffffu, min_sc, o);
            const int ovic = __shfl_xor_sync(0xffffffffu, victim, o);
            if (ovic >= 0 && (min_sc > osc || (min_sc == osc && ovic < victim))) {
                min_sc = osc;
                victim = ovic;
            }
        }
        // 最も冷えている1軍でもスコア swap_min_sc 以上（既定 64 = 直近約10ステップ以内に稼働）なら現役とみなして
        // 入れ替えを中止。
        // reduce 済みなので victim も min_sc も全 lane で同一 = 以下の分岐が warp を分裂させず、k も全 lane で
        // 同じ回数進む（上の shuffle は全 lane が同じ周回数で出会う必要がある）。
        if (victim < 0 || min_sc >= ec.swap_min_sc) break;

        if (const int o = ec.owner[victim]; o >= 0) {
            ec.slot_of[o] = -1;
            ec.ep_gu[o] = ec.host_gu[o];
            ec.ep_dn[o] = ec.host_dn[o];
            freq[o] = ec.swap_cool; // 退避した元1軍も完全0にはせず余熱（既定 32）を残す
        }
        ec.owner[victim] = -2;
        ec.ref[victim] = 2;
        freq[g] = ec.swap_seed; // 昇格した新1軍に初期保護スコア（既定 192）を付与
        // 上の更新は全 lane が同じ cell へ同じ値を書く（同一 warp 内なので 1 命令に集約され、lane 間の可視性問題
        // は起きない）。list は 1 本なので lane 0 に書かせる。
        if (lane == 0) list[1 + k] = (victim << 16) | (g & 0xffff);
        ++k;
        __syncwarp();   // 入れ替えた直後の slot_of / ref / freq を、次の昇格の victim 探索（全 lane）へ渡す
    }
    __syncwarp();

    for (int j = lane; j < nj; j += 32) {
        const int s = ec.slot_of[base + jobs[j].w];
        if (s >= s0) ec.ref[s] = 1;
    }
    if (lane == 0) list[0] = k;
}
template <int T>
__global__ void __launch_bounds__(RR_THREADS) k_router_route(const float* __restrict__ W, const float* __restrict__ x,
                                                            float* __restrict__ logits, int* __restrict__ topi,
                                                            float* __restrict__ topw, Job* __restrict__ gu, Job* __restrict__ dn,
                                                            int* __restrict__ njobs, unsigned* __restrict__ counter,
                                                            const ExpertCache ec, int layer, int* list, const ShexpUp su,
                                                            CpuMoeBox* d_cpu_box, const char* __restrict__ l2_map,
                                                            const unsigned char* __restrict__ xq_rows, int l2_cap,
                                                            int box_dma, unsigned long long* prof) {
    static_assert(RR_THREADS == Q8S_THREADS, "the shared expert's q8s blocks in the router's launch");
    constexpr int NC = N / 4 / 32 / RR_WPR, L = NEXP + 1;   // float4 chunks per lane
    const int nrr = (int) gridDim.x - su.blocks;              // the router's own blocks; the shared expert's after them
    if ((int) blockIdx.x >= nrr) {
        shexp_up_block<T>(su, blockIdx.x - nrr);
        return;
    }
    const int e = threadIdx.x, warp = e >> 5, lane = e & 31, rw = warp / RR_WPR, half = warp % RR_WPR;
    const int row = blockIdx.x * RR_ROWS + rw;
    __shared__ float rsum[T][RR_THREADS / 32];
    if (row < L) {
        const float4* w4 = reinterpret_cast<const float4*>(W + (size_t) row * N) + half * NC * 32;
        float4 wv[NC];
#pragma unroll
        for (int i = 0; i < NC; ++i) wv[i] = __ldg(w4 + i * 32 + lane);
        // unrolled over the tokens: each pair's x loads and sums run beside the others' (rolled, the pairs waited on
        // each other: one wave of blocks, so latency set the time). Each logit's summation order is unchanged
#pragma unroll
        for (int t = 0; t < T; t += 2) {
            const bool two = t + 1 < T;
            const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) t * N) + half * NC * 32;
            const float4* y4 = two ? x4 + N / 4 : x4;
            float a = 0.f, c = 0.f;
#pragma unroll
            for (int i = 0; i < NC; ++i) {
                const float4 b = x4[i * 32 + lane], d = y4[i * 32 + lane];
                a += wv[i].x * b.x + wv[i].y * b.y + wv[i].z * b.z + wv[i].w * b.w;
                c += wv[i].x * d.x + wv[i].y * d.y + wv[i].z * d.z + wv[i].w * d.w;
            }
            a = wsum(a);
            c = wsum(c);
            if (lane == 0) {
                rsum[t][warp] = a;
                if (two) rsum[t + 1][warp] = c;
            }
        }
    }
    __syncthreads();
    for (int q = e; q < T * RR_ROWS; q += RR_THREADS) {
        const int t = q / RR_ROWS, r = q % RR_ROWS, lrow = blockIdx.x * RR_ROWS + r;
        if (lrow < L) logits[(size_t) t * L + lrow] = rsum[t][r * RR_WPR] + rsum[t][r * RR_WPR + 1];
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (e == 0) last = atomicAdd(counter, 1u) == (unsigned) nrr - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    // FNX_DEC_PROF: the routing's own arithmetic ends here - every block has fenced, so the logits are all written -
    // and everything below is one block, in series. Three marks split it (dec_prof.hpp): here, below the job list,
    // below the cache plan. A null buffer (every run that did not ask) costs one test on one thread.
    if (prof && e == 0) FNX_DP_NOW(prof[0]);
    // top 10 per token: warp w takes tokens w, w + 8, ...; lane l holds experts l + 32 i
    __shared__ int ex[MAXT * TOPK];
    static_assert(T * TOPK < RR_THREADS, "a thread per pick and one more (the job count) below");
#pragma unroll 1
    for (int t = warp; t < T; t += RR_THREADS / 32) {
        float v[NEXP / 32];
#pragma unroll
        for (int i = 0; i < NEXP / 32; ++i) v[i] = __ldcg(logits + (size_t) t * L + lane + 32 * i);
        unsigned taken = 0;
        float top0 = 0.f, z = 0.f, wk = 0.f;
#pragma unroll 1
        for (int k = 0; k < TOPK; ++k) {
            float bv = -INFINITY;
            int bi = NEXP;
#pragma unroll
            for (int i = 0; i < NEXP / 32; ++i)
                if (!(taken >> i & 1u) && v[i] > bv) { bv = v[i]; bi = lane + 32 * i; }
#pragma unroll
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            // A row whose logits are all NaN (or all -inf) never wins a comparison, so the sentinel survives the
            // reduce. Kept as-is it indexes one past the shared arrays below: firstpair[NEXP] lands on slots[0],
            // jobof[NEXP] reads whatever follows, and the wild job index that comes out of it writes gu[j] outside
            // shared memory -- the write the two Turing cards faulted on (Xid 31, FAULT_PDE ... VIRT_WRITE).
            // Clamping to expert 0 changes only a row that is already garbage; a normal row always has bi < NEXP.
            if (bi >= NEXP) bi = 0;
            if ((bi & 31) == lane) taken |= 1u << (bi >> 5);
            if (k == 0) top0 = bv;
            const float ek = __expf(bv - top0);
            z += ek;
            if (lane == k) {
                wk = ek;
                topi[t * TOPK + k] = bi;
                ex[t * TOPK + k] = bi;
            }
        }
        if (lane < TOPK) topw[t * TOPK + lane] = wk / z;
    }
    __syncthreads();
    // jobs: one per distinct expert, numbered in the order of each expert's first pick; a pair takes the next slot of
    // its expert's job (the order of a job's rows does not matter)
    constexpr int P = T * TOPK;
    __shared__ int firstpair[NEXP], slots[NEXP], jobof[NEXP];
    __shared__ unsigned char first[MAXT * TOPK];
    for (int x2 = e; x2 < NEXP; x2 += RR_THREADS) {
        firstpair[x2] = P;
        slots[x2] = 0;
    }
    __syncthreads();
    if (e < P) atomicMin(&firstpair[ex[e]], e);
    __syncthreads();
    if (e < P) first[e] = firstpair[ex[e]] == e;
    __syncthreads();
    if (e < P && first[e]) {
        int j = 0;
        for (int q = 0; q < e; ++q) j += first[q];
        jobof[ex[e]] = j;
        gu[j].w = dn[j].w = ex[e];
    }
    __syncthreads();
    if (e < P) {
        const int j = jobof[ex[e]], s = atomicAdd(&slots[ex[e]], 1);
        gu[j].y[s] = e / TOPK;
        gu[j].out[s] = dn[j].y[s] = dn[j].out[s] = e;
    }
    __syncthreads();
    if (e < P && first[e]) gu[jobof[ex[e]]].n = dn[jobof[ex[e]]].n = slots[ex[e]];
    __shared__ int nj;
    if (e == P) {
        int n = 0;
        for (int q = 0; q < P; ++q) n += first[q];
        njobs[0] = nj = n;
        *counter = 0u;
    }
    if (!ec.n_slots) {
        if (d_cpu_box && e == 0) {
            d_cpu_box->n_miss = 0;
            d_cpu_box->n_l2 = 0;   // both counters are always this launch's answer, never last round's
        }
        // Neither mark below happens on this path. Filled here, or the ruler would read the previous window's numbers
        // for a layer that planned nothing and call the difference a stretch that ran backwards (dec_prof.hpp).
        if (prof && e == 0) {
            FNX_DP_NOW(prof[1]);
            FNX_DP_NOW(prof[2]);
        }
        return;
    }
    __syncthreads();
    if (prof && e == 0) FNX_DP_NOW(prof[1]);   // the top 10, the weights and the job list are built
    if (warp == 0) {
        cache_plan<T>(gu, nj, layer, ec, list);
        __syncwarp();
        // The plan (one warp, the LRU clock and the victim scan) ends here; what is left until this launch returns is
        // the three-way split and the pinned write with its two system fences - the last column of the report.
        if (prof && e == 0) FNX_DP_NOW(prof[2]);
    }
    if (!d_cpu_box) return;
    __syncthreads();
    // Separate VRAM-resident jobs (for GPU) vs RAM-resident misses (for CPU Hybrid TP worker) in-place
    // 1 周目（1 thread）は job の行き先（この card が残す / host worker へ渡す / expert tier へ渡す）だけを決め
    // て index を共有メモリ 3 本に書き、pinned への書込は 2 周目で block 全体に配る。行き先を決める周は「前の job
    // の行き先が次の list 番号になる」ので 1 thread のまま、list そのものは job ごとに独立した連続 word 列だから
    // どの thread が書いても出来上がる byte 列は同一（= worker が見る list は従来と一字も変わらない）。
    __shared__ int s_n_miss, s_n_l2, s_n_keep;
    __shared__ int s_src[2][MAXT * TOPK];   // [0] host worker の順、[1] tier の順（job の元 index）
    __shared__ int s_keep[MAXT * TOPK];     // この card が残す job の元 index、昇順
    if (e == 0) {
        int g_cnt = 0, m_cnt = 0, l_cnt = 0;
        const int base = layer * NEXP;
        // rev.15-M2b-2: a pick with no slot on this card but resident in the tier card's arena goes to the tier
        // instead of the host worker (l2_dec.hpp). The order is the card's slot, then the arena, then host RAM, and a
        // pick lands in exactly one of the three: what this drops from the card's jobs (njobs[0] = g_cnt) is answered
        // by exactly one of the other two, so the ring still sums each pair once.
        const bool tier_on = l2_map && layer >= 0 && layer < NL;
        const int lcap = (l2_cap > 0 && l2_cap < P) ? l2_cap : P;
        for (int j = 0; j < nj; ++j) {
            // Read the two words this branch needs and nothing else. Taking the whole job by value is a 136-byte
            // struct copy, and with no room left in the register file the compiler spills it to local memory - the
            // cuobjdump of this kernel showed STACK 136 for exactly that copy, on a path that runs once per pick of
            // the layer, in one thread, on the card's own critical path.
            const int w = gu[j].w, n = gu[j].n;
            if (ec.slot_of[base + w] >= 0) {
                s_keep[g_cnt++] = j;
            } else if (tier_on && l_cnt < lcap && n > 0 && n <= MAXT && l2_map[base + w]) {
                // the job's shape is checked here as well: what goes to the tier lands in the box's [l2][MAXT] rows,
                // so a job wider than the box stays with the cards and the host worker rather than being written past
                // the end of one of its lists
                s_src[1][l_cnt++] = j;
            } else {
                s_src[0][m_cnt++] = j;
            }
        }
        s_n_miss = m_cnt;
        s_n_l2 = l_cnt;
        s_n_keep = g_cnt;
        njobs[0] = g_cnt;
        d_cpu_box->layer = layer;
        d_cpu_box->T = T;
        d_cpu_box->n_miss = m_cnt;
        d_cpu_box->n_l2 = l_cnt;
    }
    __syncthreads();
    // 2 周目: worker が読む 2 本の list を block 全体で書く。1 job = 1 thread で、自分の job の語だけを自分の
    // list 番号へ置くので、thread をどう配っても出来上がる配列は従来と同じ。pinned 越しの細切れ書込を 1 thread
    // 直列でやっていた事こそが、物差し最後列（pinned_split）の正体だった。
    for (int q = e; q < s_n_miss + s_n_l2; q += RR_THREADS) {
        const bool to_tier = q < s_n_l2;
        const int i = to_tier ? q : (q - s_n_l2);
        // The same reason as above, on the road that already runs one thread per job: only the words below are ever
        // read, so binding them by reference keeps the whole 136-byte struct out of the register file.
        const Job& jb = gu[s_src[to_tier][i]];
        int* pw = to_tier ? d_cpu_box->l2_w : d_cpu_box->miss_w;
        int* pn = to_tier ? d_cpu_box->l2_n : d_cpu_box->miss_n;
        int* py = to_tier ? &d_cpu_box->l2_y[i][0] : &d_cpu_box->miss_y[i][0];
        int* po = to_tier ? &d_cpu_box->l2_out[i][0] : &d_cpu_box->miss_out[i][0];
        pw[i] = jb.w;
        pn[i] = jb.n;
        for (int s = 0; s < jb.n; ++s) {
            py[s] = jb.y[s];
            po[s] = jb.out[s];
        }
    }
    // box_dma（kernels.cu の router_route）が立つ時、この行は起動より前に copy engine が box へ届ている。block 全体
    // に配っても同じ byte 列になるだけで、細切れの PCIe 書込を 1 launch の前に直列に置く時間が消えない。なのでここは
    // 素通りする。barrier の位置と数、そしてこの先唯一の system fence（下）は一切動かさない。
    if (!box_dma && s_n_miss > 0) {
        // Sixteen bytes at a time where both ends allow it: this is the window's own activation, so a whole row per
        // token crosses the link every layer, and a word per thread from one block never gets enough of them into
        // the air to cover the latency. Every model's row is a whole number of float4s (static_assert below); the
        // scalar road is the answer to a base the compiler cannot see is aligned, and it lands the same bytes.
        static_assert(N % 4 == 0, "the pinned activation rows are walked in float4s, so a row has to divide by four");
        constexpr int NX4 = N / 4;   // one row, as float4s
        if ((((uintptr_t) &d_cpu_box->x_in[0] | (uintptr_t) x) & 15u) == 0) {
            const float4* src = reinterpret_cast<const float4*>(x);
            float4* dst = reinterpret_cast<float4*>(&d_cpu_box->x_in[0]);
            for (int i = e; i < T * NX4; i += RR_THREADS) dst[i] = src[i];
        } else {
            for (int i = e; i < T * N; i += RR_THREADS) d_cpu_box->x_in[i] = x[i];
        }
    }
    __syncthreads();
    // 3 周目: この card が残す job だけを前へ詰める（njobs[0] が読む先）。詰めは list を読み終えた後でなければならない
    // ので上の barrier が境目になる。詰めるのは高々 job 160 個の device 側コピー（pinned 越しではない）だが、1 thread
    // 直列の 136 byte コピーを job 数だけ重ねれば物差しの pin_write 列へそのまま乗る。以前 1 thread だった理由は
    // 「元 index が詰め先と重なり得る」ことそのものではなく、読む前に別の回が上書きし得ることだった。s_keep は昇順で
    // s_keep[q] >= q だから、q より前の回が書く index（0 以上 q - 1 以下）は q が読む index より必ず小さく、q 以降の回が
    // 書く index（q 以上）は q が読む index と同じで、同じ場合はコピー自体が無い（src == q）。つまり q の読みを q の書きより
    // 前に終わらせておけば（warp 内で syncwarp を挟む）並列でも byte 列は同一で、降順にするとこの前提は崩れる。
    static_assert(sizeof(Job) % sizeof(uint2) == 0, "the compaction walks a job in eight-byte words");
    constexpr int JW = (int) (sizeof(Job) / sizeof(uint2));   // one job, as words
    static_assert(JW <= 32, "one warp has to carry a whole job in one pass");
    if ((((uintptr_t) &gu[0] | (uintptr_t) &dn[0]) & (sizeof(uint2) - 1u)) == 0) {
        // one warp, one job per turn, each lane carrying its own two words of the gate|up and the down job. The road
        // below is only the answer to a base this file cannot see is aligned, and it lands the same bytes.
        if (e < 32) {
            for (int q = 0; q < s_n_keep; ++q) {
                const int src = s_keep[q];
                if (src != q) {
                    uint2 vg, vd;
                    if (e < JW) {
                        vg = reinterpret_cast<const uint2*>(&gu[src])[e];
                        vd = reinterpret_cast<const uint2*>(&dn[src])[e];
                    }
                    __syncwarp();
                    if (e < JW) {
                        reinterpret_cast<uint2*>(&gu[q])[e] = vg;
                        reinterpret_cast<uint2*>(&dn[q])[e] = vd;
                    }
                    __syncwarp();
                }
            }
        }
    } else if (e == 0) {
        for (int q = 0; q < s_n_keep; ++q) {
            const int src = s_keep[q];
            if (src != q) {
                gu[q] = gu[src];
                dn[q] = dn[src];
            }
        }
    }
    // The tier reads this card's activation rows as they already stand (q8_1), which is what lets it run the very
    // gate|up and down kernels the cards run on the same bytes; only the window's rows, and only for a round that
    // has picks of its own. The rows and the misses are both written before the single counter bump below, so a
    // worker woken by that counter sees both lists whole.
    // ... and with box_dma the tier's rows crossed the link by the copy engine before this launch, which is the same
    // bytes earlier in the stream: the counter below still comes after everything the tier reads.
    if (!box_dma && s_n_l2 > 0 && xq_rows) {
        constexpr int WROW = (int) (q8_1_bytes(N) / 4);   // one activation row, as words
        if (WROW % 4 == 0 && ((((uintptr_t) &d_cpu_box->x_q8[0] | (uintptr_t) xq_rows) & 15u) == 0)) {
            constexpr int WQ4 = (int) (q8_1_bytes(N) / 16);   // one activation row, as 16-byte chunks
            const uint4* src = reinterpret_cast<const uint4*>(xq_rows);
            uint4* dst = reinterpret_cast<uint4*>(&d_cpu_box->x_q8[0]);
            for (int i = e; i < T * WQ4; i += RR_THREADS) dst[i] = src[i];
        } else {
            const unsigned* src = reinterpret_cast<const unsigned*>(xq_rows);
            unsigned* dst = reinterpret_cast<unsigned*>(&d_cpu_box->x_q8[0]);
            for (int i = e; i < T * WROW; i += RR_THREADS) dst[i] = src[i];
        }
    }
    __syncthreads();
    if ((s_n_miss > 0 || s_n_l2 > 0) && e == 0) {
        // FNX_DEC_PROF, one stage deeper still: the report's pinned_split column runs from the end of the plan to the
        // next node of the stream, and the measurements said the bytes are not in it - with the activation rows moved
        // to the copy engine and the shared expert unbundled from the router, the column did not move at all. So the
        // last stretch is cut into three here: pin_write up to the fence (the lists and, on the old road, the rows),
        // pin_fence for the system fence and the two counters themselves, and pin_exit from the counter to that next
        // node - which is the kernel retiring plus the stamp node's own start, so a big pin_exit means the block is
        // still finishing work, not crossing the link. Layers with no picks never reach this brace: the report then
        // charges the whole column to pin_write, so the three still add up to it either way (dec_prof.hpp).
        if (prof) FNX_DP_NOW(prof[4]);
        // One system fence, in front of the counters. Everything the workers read was written above the barrier
        // above, and nothing after this point is written into the box - so the second fence the old code paid for
        // had nothing left to order, and it sat on the critical path of every layer that has picks.
        __threadfence_system();
        if (s_n_miss > 0) d_cpu_box->req_seq = d_cpu_box->req_seq + 1ULL;
        if (s_n_l2 > 0) d_cpu_box->l2_req_seq = d_cpu_box->l2_req_seq + 1ULL;
        if (prof) FNX_DP_NOW(prof[5]);
    }
}

// the two halves of a quantized dot (a weight block, then one activation row): the share road below, and nothing else
#include "moe_wq.cuh"

// rows of one job: tmp[j] = W row . y[ys[j]] for j < n <= TT, G lanes per row
template <GgmlType type, int G, int TT>
__device__ __forceinline__ void job_rows(const char* wr, bool live, int ncols, int n, const block_q8_1* y, const int* ys,
                                         int y_stride, float* tmp) {
    constexpr int qk = qtraits<type>::qk, qi = qtraits<type>::qi, vdr = vdr_of<type>();
    constexpr int per_block = qi / vdr;
    static_assert(G >= per_block && G % per_block == 0, "G must cover a block");
    constexpr int bpi = G / per_block;
    const int gl = threadIdx.x % G, bpr = ncols / qk;
    if (live)
#pragma unroll 8
        for (int kbx = gl / per_block; kbx < bpr; kbx += bpi) {
            const int kby = kbx * (qk / QK8_1), kqs = vdr * (gl % per_block);
#pragma unroll
            for (int j = 0; j < TT; ++j)
                if (j < n) tmp[j] += vdot<type>(wr, y + (size_t) ys[j] * y_stride + kby, kbx, kqs);
        }
}

// the same rows with the kbx walk not unrolled, for the walk road only. A block that walks its jobs holds the row loop's
// accumulators across a barrier and a loop back-edge, and with the walk unrolled eight the body needs more registers
// there than the plain one does: ptxas then moved the TT accumulators into local memory (STACK 8..16 on the 38-layer
// window's type, measured). Terms and their order are untouched - an unroll only groups the same ascending kbx steps.
template <GgmlType type, int G, int TT>
__device__ __forceinline__ void job_rows_walk(const char* wr, bool live, int ncols, int n, const block_q8_1* y, const int* ys,
                                              int y_stride, float* tmp) {
    constexpr int qk = qtraits<type>::qk, qi = qtraits<type>::qi, vdr = vdr_of<type>();
    constexpr int per_block = qi / vdr;
    static_assert(G >= per_block && G % per_block == 0, "G must cover a block");
    constexpr int bpi = G / per_block;
    const int gl = threadIdx.x % G, bpr = ncols / qk;
    if (live)
#pragma unroll 1
        for (int kbx = gl / per_block; kbx < bpr; kbx += bpi) {
            const int kby = kbx * (qk / QK8_1), kqs = vdr * (gl % per_block);
#pragma unroll
            for (int j = 0; j < TT; ++j)
                if (j < n) tmp[j] += vdot<type>(wr, y + (size_t) ys[j] * y_stride + kby, kbx, kqs);
        }
}

// the same rows with the weight block decoded once for all TT tokens (8b-v2). Bit-for-bit the plain road: the kbx walk is
// the same ascending sequence, and each token adds up the same terms in the same order - the weight bytes just stop being
// read and unpacked TT times. A type with no payload in moe_wq.cuh never reaches here (the launcher's wq_ready test picks
// the plain road for it), so the static_assert below is a compiler promise, not a runtime test.
template <GgmlType type, int G, int TT>
__device__ __forceinline__ void job_rows_share(const char* wr, bool live, int ncols, int n, const block_q8_1* y, const int* ys,
                                               int y_stride, float* tmp) {
    constexpr int qk = qtraits<type>::qk, qi = qtraits<type>::qi, vdr = vdr_of<type>();
    constexpr int per_block = qi / vdr;
    static_assert(G >= per_block && G % per_block == 0, "G must cover a block");
    static_assert(wq_ready<type>, "the share road needs a weight payload for the type");
    constexpr int bpi = G / per_block;
    const int gl = threadIdx.x % G, bpr = ncols / qk;
    if (live)
        // deliberately no unroll here: an unrolled kbx walk keeps a payload live per step of the walk on top of the TT
        // accumulators, and that is what pushes the body past 64 registers (the payload is one iteration's, no further)
        for (int kbx = gl / per_block; kbx < bpr; kbx += bpi) {
            const int kby = kbx * (qk / QK8_1), kqs = vdr * (gl % per_block);
            const Wq<type> pay = wq_load<type>(wr, kbx, kqs);
#pragma unroll
            for (int j = 0; j < TT; ++j)
                if (j < n) tmp[j] += wq_dot<type>(pay, y + (size_t) ys[j] * y_stride + kby, kqs);
        }
}

// TT: the most rows a job has in this launch (the window's T): the loop unrolls that far, not to MAXT
template <int G, int TT = MAXT>
__device__ __forceinline__ void job_store(const float* tmp, int n, bool live, int row, const int* outs, float* out, int out_stride) {
    const int gl = threadIdx.x % G;
#pragma unroll
    for (int j = 0; j < TT; ++j) {
        if (j >= n) break;
        float v = tmp[j];
#pragma unroll
        for (int o = G / 2; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (live && gl == 0) out[(size_t) outs[j] * out_stride + row] = v;
    }
}

// one thread's dot of U columns of a weight row (its unit `u`) with one q8_1 activation row
template <GgmlType type, int U>
__device__ __forceinline__ float unit_dot(const char* wrow, int u, const block_q8_1* y) {
    constexpr int qk = qtraits<type>::qk, qi = qtraits<type>::qi, vdr = vdr_of<type>();
    float s = 0.f;
    if constexpr (U % qk == 0) {
#pragma unroll
        for (int b = 0; b < U / qk; ++b) {
            const int kbx = u * (U / qk) + b;
#pragma unroll
            for (int i = 0; i < qi / vdr; ++i) s += vdot<type>(wrow, y + kbx * (qk / QK8_1), kbx, vdr * i);
        }
    } else {
        __trap();   // a type whose blocks are wider than the unit: the launcher refuses it
    }
    return s;
}

#include "moe_w.cuh"

// gate|up: rows [0, 2 * ffs) of each job [0, *njobs)
template <GgmlType TA, int G, int TT>
__global__ void __launch_bounds__(MMVQ_THREADS) k_moe_gu(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                       const block_q8_1* __restrict__ y, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ Job jb;
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int row = blockIdx.x * (MMVQ_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const int r = live ? row : 0;
    float tmp[TT] = {};
    job_rows<TA, G, TT>(moe_expert(w, jb.w) + (size_t) r * w.row_a, live, w.ncols, jb.n, y, jb.y, w.ncols / 32, tmp);
    job_store<G, TT>(tmp, jb.n, live, row, jb.out, out, w.nrows);
}

// down: one block per (job, rows_per_block rows). The block first makes its tokens' h = silu(gate) * up (gu rows
// jb.y[j] of [gate (ffs) | up (ffs)]) as q8_1 in shared memory; thread (row, u) then dots its 32-column unit u of the
// row with each token's h, and the block sums a row's units into out row jb.out[j]
constexpr int DN_THREADS = 256, DN_U = 32, DN_MAXB = FF_CARD_MAX / 32 > 8 ? FF_CARD_MAX / 32 : 8;   // DN_MAXB: ffs / 32 on any card

// every pair's h for k_moe_down, made once by k_moe_h (each of the ~70 down blocks of a job made its own). One MoE runs at
// a time on a card (its window's stream), so one buffer per card
__device__ block_q8_1 g_moe_hq[MAXT * TOPK][DN_MAXB];

// h = silu(gate) * up of pair row e of gu ([gate (ffs) | up (ffs)]) as q8_1, a warp per (pair, 32 columns)
__global__ void k_moe_h(const float* __restrict__ gu, int ffs, int npairs) {
    const int nb = ffs / DN_U, q = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (q >= npairs * nb) return;
    const int e = q / nb, b = q % nb;
    const float* g = gu + (size_t) e * 2 * ffs;
    const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
    const float amax = wmax(fabsf(xi)), sm = wsum(xi);
    const float d = amax / 127.0f;
    block_q8_1& h = g_moe_hq[e][b];
    h.qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
    if (lane == 0) h.ds = make_half2(__float2half(d), __float2half(sm));
}

// PRE: the pairs' h made by k_moe_h (past 8 rows: kbench 16 rows 82.9 -> 70.7 us); else each block makes its own (the
// extra launch costs more than it saves: 5 rows 30.7 -> 31.7).
// WALK and HOIST pick the body at compile time, the way gu's MD does: a body that can walk jobs, or can unroll its j
// loop, has more live values to hold, and a run-time test keeps both shapes inside one body. A plain build measured the
// run-time roads costing 4 to 13 registers on every down window (Q4_0 40 -> 50, IQ3_S 42 -> 46) even with both knobs
// off, so the road is part of the type. WALK false and HOIST false is the body this kernel has always had (one block a
// job, weights straight from global, the j loop as it was); moe_launch only names the other three, and only for the
// windows whose knob asked for them. Every road sums a row's units in the order it always had, so the answers are the
// same bits.
//   WALK 0 = one block a job, as it was   WALK 1 = walk a clamped grid by job_stride (8b-3)
//   HOIST 0 = the j loop as it was        HOIST 1 = unroll it so one row shares its decode (8b-2)
template <GgmlType TA, bool PRE, bool HOIST>
__device__ __forceinline__ void dn_job(const MoeW& w, const Job* __restrict__ jobs, const float* __restrict__ gu,
                                       float* __restrict__ out, Job& jb, block_q8_1 (*hq)[DN_MAXB],
                                       float(*part)[DN_THREADS], int ji, bool stale) {
    if (stale) __syncthreads();   // the last job's h, parts and outs are read out before its record goes
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int ffs = w.ncols, nb = ffs / DN_U, n = jb.n;
    if constexpr (PRE) {
        static_assert(sizeof(block_q8_1) == 36, "a q8_1 block is 9 words");
        for (int q = threadIdx.x; q < n * nb * 9; q += DN_THREADS) {
            const int jb9 = q / 9, j = jb9 / nb, b = jb9 % nb;
            reinterpret_cast<int*>(&hq[j][b])[q % 9] = reinterpret_cast<const int*>(&g_moe_hq[jb.y[j]][b])[q % 9];
        }
    } else {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
        for (int q = warp; q < n * nb; q += DN_THREADS / 32) {
            const int j = q / nb, b = q % nb;
            const float* g = gu + (size_t) jb.y[j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            hq[j][b].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) hq[j][b].ds = make_half2(__float2half(d), __float2half(sm));
        }
    }
    __syncthreads();
    const int rpb = DN_THREADS / nb, r = threadIdx.x / nb, u = threadIdx.x % nb;
    const int row = blockIdx.x * rpb + r;
    const bool live = r < rpb && row < w.nrows;
    if (live) {
        const char* wr = moe_expert(w, jb.w) + (size_t) row * w.row_a;   // 8b-2: none of it follows the job, so the walk
        if constexpr (HOIST) {   // hoists it and the row's unit offsets out of the job loop
#pragma unroll 8
            for (int j = 0; j < n; ++j) part[j][threadIdx.x] = unit_dot<TA, DN_U>(wr, u, hq[j]);
        } else {
            for (int j = 0; j < n; ++j) part[j][threadIdx.x] = unit_dot<TA, DN_U>(wr, u, hq[j]);
        }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < n * rpb; e += DN_THREADS) {
        const int j = e / rpb, rr = e % rpb, orow = blockIdx.x * rpb + rr;
        if (orow >= w.nrows) continue;
        float s = 0.f;
        for (int k = 0; k < nb; ++k) s += part[j][rr * nb + k];
        out[(size_t) jb.out[j] * w.nrows + orow] = s;
    }
}

template <GgmlType TA, bool PRE, bool WALK, bool HOIST>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                        const float* __restrict__ gu, float* __restrict__ out, int job_stride) {
    __shared__ Job jb;
    __shared__ block_q8_1 hq[MAXT][DN_MAXB];
    extern __shared__ float dn_part[];   // [the window's T][DN_THREADS] (launched with that much): MAXT's would halve the
    float(*part)[DN_THREADS] = reinterpret_cast<float(*)[DN_THREADS]>(dn_part);   // blocks an SM holds
    if constexpr (WALK) {
#pragma unroll 1
        for (int ji = blockIdx.y, turn = 0; ji < *njobs; ji += job_stride, ++turn)
            dn_job<TA, PRE, HOIST>(w, jobs, gu, out, jb, hq, part, ji, turn != 0);
    } else {
        const int ji = blockIdx.y;
        if (ji < *njobs) dn_job<TA, PRE, HOIST>(w, jobs, gu, out, jb, hq, part, ji, false);
    }
}

template <GgmlType type> constexpr int per_block_of() { return qtraits<type>::qi / vdr_of<type>(); }
template <GgmlType type> constexpr bool unit_ok(int U) { return U % qtraits<type>::qk == 0; }

// lanes per row: enough to keep every block of a row busy (as mmvq picks them)
template <GgmlType TA> int moe_g(int ncols) {
    constexpr int pa = per_block_of<TA>();
    const int lanes = (ncols / qtraits<TA>::qk) * pa;
    int G = pa;
    while (G < lanes && G < 32) G *= 2;
    return G;
}

// k_moe_gu for BigJobs: the job's pairs MAXT at a time through the row
template <GgmlType TA, int G>
__global__ void __launch_bounds__(MMVQ_THREADS) k_moe_gu_big(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                           const block_q8_1* __restrict__ y, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    load_bigjob(jb, jobs + ji);
    const int row = blockIdx.x * (MMVQ_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    const int r = live ? row : 0;
#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += MAXT) {
        const int nb = min(MAXT, jb.n - b0);
        float tmp[MAXT] = {};
        job_rows<TA, G, MAXT>(moe_expert(w, jb.w) + (size_t) r * w.row_a, live, w.ncols, nb, y, jb.y + b0, w.ncols / 32, tmp);
        job_store<G>(tmp, nb, live, row, jb.out + b0, out, w.nrows);
    }
}

// k_moe_down for BigJobs: per MAXT pairs, their h into shared memory, the dots, the sums
template <GgmlType TA>
__global__ void __launch_bounds__(DN_THREADS) k_moe_down_big(MoeW w, const BigJob* __restrict__ jobs, const int* __restrict__ njobs,
                                                            const float* __restrict__ gu, float* __restrict__ out) {
    const int ji = blockIdx.y;
    if (ji >= *njobs) return;
    __shared__ BigJob jb;
    __shared__ block_q8_1 hq[MAXT][DN_MAXB];
    __shared__ float part[MAXT][DN_THREADS];
    load_bigjob(jb, jobs + ji);
    const int ffs = w.ncols, nb = ffs / DN_U, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rpb = DN_THREADS / nb, r = threadIdx.x / nb, u = threadIdx.x % nb;
    const int row = blockIdx.x * rpb + r;
    const bool live = r < rpb && row < w.nrows;
    const char* wr = moe_expert(w, jb.w) + (size_t) (live ? row : 0) * w.row_a;
#pragma unroll 1
    for (int b0 = 0; b0 < jb.n; b0 += MAXT) {
        const int n = min(MAXT, jb.n - b0);
        for (int q = warp; q < n * nb; q += DN_THREADS / 32) {
            const int j = q / nb, b = q % nb;
            const float* g = gu + (size_t) jb.y[b0 + j] * 2 * ffs;
            const float xi = silu_(g[b * 32 + lane]) * g[ffs + b * 32 + lane];
            const float amax = wmax(fabsf(xi)), sm = wsum(xi);
            const float d = amax / 127.0f;
            hq[j][b].qs[lane] = amax == 0.0f ? 0 : (int8_t) roundf(xi / d);
            if (lane == 0) hq[j][b].ds = make_half2(__float2half(d), __float2half(sm));
        }
        __syncthreads();
        if (live)
            for (int j = 0; j < n; ++j) part[j][threadIdx.x] = unit_dot<TA, DN_U>(wr, u, hq[j]);
        __syncthreads();
        for (int e = threadIdx.x; e < n * rpb; e += DN_THREADS) {
            const int j = e / rpb, rr = e % rpb, orow = blockIdx.x * rpb + rr;
            if (orow >= w.nrows) continue;
            float s = 0.f;
            for (int k = 0; k < nb; ++k) s += part[j][rr * nb + k];
            out[(size_t) jb.out[b0 + j] * w.nrows + orow] = s;
        }
        __syncthreads();
    }
}

template <GgmlType TA>
void moe_launch_big(bool down, const MoeW& w, const BigJob* jobs, const int* njobs, int njobs_cap, const void* in, float* out,
                    cudaStream_t s) {
    if (down) {
        if (!unit_ok<TA>(DN_U) || w.ncols / DN_U > DN_MAXB)
            throw std::runtime_error("moe_down: shape or type does not fit the units");
        const int rpb = DN_THREADS / (w.ncols / DN_U);
        k_moe_down_big<TA><<<dim3((w.nrows + rpb - 1) / rpb, njobs_cap), DN_THREADS, 0, s>>>(w, jobs, njobs, (const float*) in, out);
        return;
    }
    const int G = moe_g<TA>(w.ncols);
#define FNX_MB(g)                                                                                                        \
    {                                                                                                                    \
        const dim3 grid((w.nrows + MMVQ_THREADS / g - 1) / (MMVQ_THREADS / g), njobs_cap);                              \
        k_moe_gu_big<TA, g><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, (const block_q8_1*) in, out);                 \
        return;                                                                                                          \
    }
    if constexpr (per_block_of<TA>() <= 4) { if (G == 4) FNX_MB(4) }
    if constexpr (per_block_of<TA>() <= 8) { if (G == 8) FNX_MB(8) }
    if constexpr (per_block_of<TA>() <= 16) { if (G == 16) FNX_MB(16) }
    FNX_MB(32)
#undef FNX_MB
}

// 8b-3: fewer idle blocks when a window has few jobs (FNX_MOE_GRID_Y, 0 = one block a job as before). The grid a graph
// captured is fixed, so a clamped grid walks its jobs by job_stride: every job still runs, each block still owns the
// same rows and sums them the same way, so the answers are the same bits.
constexpr int MOE_JOB_STRIDE_ALL = 1 << 30;   // past any job count: the loop runs once, like the early return it replaces

inline int moe_grid_y(int slots) {
    static const long long v = env_int("FNX_MOE_GRID_Y", 0);
    return v > 0 && v < (long long) slots ? (int) v : slots;
}

// 8b-v2: decode one weight block once and dot it for every token of the window (FNX_MOE_WSHARE, 0 = the weights are read
// and unpacked once a token, exactly as they always were). The gate|up job loop walks the same expert weight row for
// j = 0..n-1 tokens; the activation is the part that changes with j and it is small (the window's q8_1 rows, hot in L1),
// so repeating the weight side is pure loss - it is what the measured read rate shows (155 GB/s at T 1, 140 at 2, 132 at 3,
// 99 at 6). moe_wq.cuh cuts each dot in two so the weight half can live in registers over the j loop. It adds no shared
// memory, no barrier and no L1 carveout (the 8b-1 stage road did, and measured slower on the GPU itself: 3.10 -> 3.35 ms
// for the same window), and it reaches only the windows and types that fit the register budget.
inline int moe_wshare() {
    static const int on = env_int("FNX_MOE_WSHARE", 0) != 0 ? 1 : 0;
    return on;
}

// 8b-2: let a down row's j loop share one decode of its weight row. unit_dot reads the row through a __restrict__
// pointer at offsets that do not depend on j, so an unrolled j loop folds the loads and the dequant; each j still adds
// up its own terms in its own order, so the sums are the same bits.
inline int moe_dn_hoist() {
    static const int on = env_int("FNX_MOE_DHOIST", 0) != 0 ? 1 : 0;
    return on;
}

// 8b-5: what a MoE launch really had, for the decode probe. A block of one reads *njobs on the device, so the counts
// cost no host round trip and ride inside the captured graph; FNX_DEC_PROF=0 never launches it (no extra node).
__global__ void k_moe_probe(const int* __restrict__ njobs, unsigned long long* __restrict__ ctr, long long job_slots,
                            long long gx, long long rows_per_job, long long row_bytes, long long sd_rows,
                            long long sd_bytes, long long t, int dn) {
    const long long na = *njobs > 0 ? (long long) *njobs : 0;
    const long long act = na < job_slots ? na : job_slots;
    ctr[0] = (unsigned long long) na * (unsigned long long) rows_per_job;
    ctr[1] = ((unsigned long long) job_slots << 32) | (unsigned long long) (unsigned int) act;
    ctr[2] = (unsigned long long) (job_slots - act) * (unsigned long long) gx;
    if (dn) { ctr[3] = 1ULL; return; }
    ctr[3] = ctr[0] * (unsigned long long) row_bytes;
    ctr[4] = (unsigned long long) sd_rows;
    ctr[5] = (unsigned long long) sd_bytes;   // the shared expert's rows times their bytes: int8 a column, f16 scale per 32
    ctr[6] = (unsigned long long) t;
    ctr[7] = 1ULL;
}
// 8b-v2: where a probe is held between the launch it describes and the point past the layer's last stamp where it can run.
// The shape it reports is fixed at launch time, and the one value it reads on the device (*njobs) is written by the router
// before the layer's first MoE launch, so holding it costs nothing and reports the same numbers. One slot a kind, so a
// layer's gate|up and its down each wait for the same flush; a run with the ruler off never fills a slot (ctr is null) and
// never launches the probe, exactly as before.
struct MoeProbe {
    const int* njobs = nullptr;
    unsigned long long* ctr = nullptr;
    long long job_slots = 0, gx = 0, rows_per_job = 0, row_bytes = 0, sd_rows = 0, sd_bytes = 0, t = 0;
    int dn = 0;
};

inline MoeProbe& moe_probe_slot(int dn) {
    static thread_local MoeProbe hold[2];
    return hold[dn != 0];
}

inline void moe_probe_hold(const int* njobs, unsigned long long* ctr, long long job_slots, long long gx, long long rows_per_job,
                           long long row_bytes, long long sd_rows, long long sd_bytes, long long t, int dn) {
    if (ctr == nullptr) return;   // the ruler is off: no slot, no node, no cost
    MoeProbe& h = moe_probe_slot(dn);
    h.njobs = njobs;
    h.ctr = ctr;
    h.job_slots = job_slots;
    h.gx = gx;
    h.rows_per_job = rows_per_job;
    h.row_bytes = row_bytes;
    h.sd_rows = sd_rows;
    h.sd_bytes = sd_bytes;
    h.t = t;
    h.dn = dn != 0 ? 1 : 0;
}

inline void moe_probe_flush_impl(void* st) {
    cudaStream_t s = (cudaStream_t) st;
    for (int dn = 0; dn < 2; ++dn) {
        MoeProbe& h = moe_probe_slot(dn);
        if (h.ctr == nullptr) continue;
        k_moe_probe<<<1, 1, 0, s>>>(h.njobs, h.ctr, h.job_slots, h.gx, h.rows_per_job, h.row_bytes, h.sd_rows, h.sd_bytes, h.t, h.dn);
        h.ctr = nullptr;   // one report per launch, and the next layer's launch owns the slot from here on
    }
}

// the gate|up kernel for a window of T rows (a job holds at most T)
template <GgmlType TA, int G>
void gu_launch(int T, dim3 grid, cudaStream_t s, const MoeW& w, const Job* jobs, const int* njobs, const block_q8_1* y, float* out) {
    switch (T) {
        case 1: k_moe_gu<TA, G, 1><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 2: k_moe_gu<TA, G, 2><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 3: k_moe_gu<TA, G, 3><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 4: k_moe_gu<TA, G, 4><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 5: k_moe_gu<TA, G, 5><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 6: k_moe_gu<TA, G, 6><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 7: k_moe_gu<TA, G, 7><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 8: k_moe_gu<TA, G, 8><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 9: k_moe_gu<TA, G, 9><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 10: k_moe_gu<TA, G, 10><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 11: k_moe_gu<TA, G, 11><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 12: k_moe_gu<TA, G, 12><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 13: k_moe_gu<TA, G, 13><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 14: k_moe_gu<TA, G, 14><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 15: k_moe_gu<TA, G, 15><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        case 16: k_moe_gu<TA, G, 16><<<grid, MMVQ_THREADS, 0, s>>>(w, jobs, njobs, y, out); break;
        default: throw std::runtime_error("moe gate|up: T out of range");
    }
}

// gate|up with the shared expert's swiglu and down as extra rows of blocks (the other expert types' version of k_moe_gu_q4k's
// sd rows): 256-thread blocks (the shared expert's q8s blocks are Q8S_THREADS wide), G lanes a row as k_moe_gu has them, so
// every row sums its terms in the same order and the answers are the same bits
// The two 8b roads are part of the type, because they are what costs registers and stack: a body that can loop, or that can
// decode its weights two ways, leaves the row loop more live values to hold, and every window paid for that even with both
// knobs off (the decode windows of a plain build spilled 8 to 48 bytes and reached 80..128 registers). So WALK false with
// WSHARE false is the body this kernel has always had, and gu_sd_launch only names the other three for the decode windows,
// where 8b is meant.
//   WALK = a block walks several jobs (8b-3's clamped grid)    WSHARE = one weight decode feeds every token of the window
template <GgmlType TA, int G, int TT, bool WALK, bool WSHARE>
__device__ __forceinline__ void gu_job(const MoeW& w, const Job* __restrict__ jobs, const block_q8_1* __restrict__ y, float* __restrict__ out,
                                       Job& jb, int ji) {
    if (threadIdx.x == 0) jb = jobs[ji];
    __syncthreads();
    const int row = blockIdx.x * (Q8S_THREADS / G) + threadIdx.x / G;
    const bool live = row < w.nrows;
    // the row's base in a register before the call, and the same expression the plain body has: what made the walk body
    // spill on the 38-layer window's type was a row pointer the row loop had to fold per term with two possible sources
    const char* wr = moe_expert(w, jb.w) + (size_t) (live ? row : 0) * w.row_a;
    float tmp[TT] = {};
    if constexpr (WSHARE)
        job_rows_share<TA, G, TT>(wr, live, w.ncols, jb.n, y, jb.y, w.ncols / 32, tmp);
    else if constexpr (WALK)
        // the walk road takes the walk of its kbx loop not unrolled (see job_rows_walk)
        job_rows_walk<TA, G, TT>(wr, live, w.ncols, jb.n, y, jb.y, w.ncols / 32, tmp);
    else
        job_rows<TA, G, TT>(wr, live, w.ncols, jb.n, y, jb.y, w.ncols / 32, tmp);
    job_store<G, TT>(tmp, jb.n, live, row, jb.out, out, w.nrows);
}

template <GgmlType TA, int G, int TT, bool WALK, bool WSHARE>
__global__ void __launch_bounds__(Q8S_THREADS) k_moe_gu_sd(MoeW w, const Job* __restrict__ jobs, const int* __restrict__ njobs,
                                                         const block_q8_1* __restrict__ y, float* __restrict__ out, const ShexpDown sd, int sd_rows,
                                                         int job_stride) {
    if ((int) blockIdx.y < sd_rows) {
        shexp_down_blocks<TT>(sd, blockIdx.y * gridDim.x + blockIdx.x, sd_rows * gridDim.x);
        return;
    }
    if constexpr (!WALK && !WSHARE) {
        // the body verbatim as it has always been: with every knob off this must compile to the registers and the stack of
        // the kernel it replaces, or a build that runs neither road pays for both
        const int ji = blockIdx.y - sd_rows;
        if (ji >= *njobs) return;
        __shared__ Job jb;
        if (threadIdx.x == 0) jb = jobs[ji];
        __syncthreads();
        const int row = blockIdx.x * (Q8S_THREADS / G) + threadIdx.x / G;
        const bool live = row < w.nrows;
        const int r = live ? row : 0;
        float tmp[TT] = {};
        job_rows<TA, G, TT>(moe_expert(w, jb.w) + (size_t) r * w.row_a, live, w.ncols, jb.n, y, jb.y, w.ncols / 32, tmp);
        job_store<G, TT>(tmp, jb.n, live, row, jb.out, out, w.nrows);
        return;
    }
    __shared__ Job jb;
    const int na = *njobs;
    const int j0 = blockIdx.y - sd_rows;
    if constexpr (WALK) {
        // 8b-3: the clamped grid walks its jobs by job_stride, so a job is never dropped by a graph that captured a smaller
        // grid, and the walk keeps only the loop counter between turns. The barrier that keeps a block from overwriting the
        // job record another thread is still reading sits here rather than inside gu_job: this way the loop holds one copy
        // of the job body, and two copies (this file's first cut) left the window's accumulators in local memory on the
        // 38-layer type (STACK 8..16 with the walk on). ji and j0 come from blockIdx.y and na from *njobs, so every thread
        // of the block takes the branch the same way and the barrier stays well defined.
#pragma unroll 1
        for (int ji = j0; ji < na; ji += job_stride) {
            if (ji != j0) __syncthreads();
            gu_job<TA, G, TT, WALK, WSHARE>(w, jobs, y, out, jb, ji);
        }
    } else {
        if (j0 < na) gu_job<TA, G, TT, false, WSHARE>(w, jobs, y, out, jb, j0);
    }
}

// one launch of the gate|up kernel on a body picked at compile time. The road is part of the type so the default body
// stays the kernel this file has always had, with the registers and the stack that came with it.
template <GgmlType TA, int TT, bool WALK, bool WSHARE>
inline void gu_sd_body(dim3 grid, cudaStream_t s, const MoeW& w, const Job* jobs, const int* njobs, const block_q8_1* y, float* out,
                       const ShexpDown& sd, int sd_rows, int job_stride) {
    k_moe_gu_sd<TA, 32, TT, WALK, WSHARE><<<grid, Q8S_THREADS, 0, s>>>(w, jobs, njobs, y, out, sd, sd_rows, job_stride);
}

// which of the two bodies a decode window may name, decided per type at compile time. A type moe_wq.cuh holds no payload
// for (or a window too wide for the register budget) must not name the share body at all: naming it would compile a body
// that cannot decode that type's weights, and every build would pay for a kernel it can never launch.
template <GgmlType TA, int TT, bool WALK>
inline void gu_sd_pick(dim3 grid, cudaStream_t s, const MoeW& w, const Job* jobs, const int* njobs, const block_q8_1* y, float* out,
                       const ShexpDown& sd, int sd_rows, int job_stride, bool share) {
    constexpr bool can = wq_ready<TA> && TT >= 2 && TT <= wq_tt_max<TA>();
    if constexpr (can) {
        if (share)
            gu_sd_body<TA, TT, WALK, true>(grid, s, w, jobs, njobs, y, out, sd, sd_rows, job_stride);
        else
            gu_sd_body<TA, TT, WALK, false>(grid, s, w, jobs, njobs, y, out, sd, sd_rows, job_stride);
    } else
        gu_sd_body<TA, TT, WALK, false>(grid, s, w, jobs, njobs, y, out, sd, sd_rows, job_stride);
}

template <GgmlType TA>
void gu_sd_launch(int T, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const block_q8_1* y, float* out, cudaStream_t s,
                  const ShexpDown& sd, unsigned long long* ctr = nullptr) {
    if (moe_g<TA>(w.ncols) != 32) throw std::runtime_error("moe gate|up: only 32 lanes a row are compiled (rows of N columns)");
    const int gx = (w.nrows + Q8S_THREADS / 32 - 1) / (Q8S_THREADS / 32), sd_blocks = (sd.rows + Q8S_THREADS / 32 - 1) / (Q8S_THREADS / 32);
    const int sd_rows = sd.rows ? (sd_blocks + gx - 1) / gx : 0;
    // 8b-3 and 8b-v2 are decode-window roads: the prompt path's wider windows keep the grid they always had (no clamp) and
    // the body they always ran with it. Both tests are host-side and pure functions of the shape and the environment, so the
    // two TP cards make the same choice on the same window and stay in step.
    const bool dec = T >= 1 && T <= 8;
    const int jobs_grid = dec ? moe_grid_y(njobs_max) : njobs_max;
    const int job_stride = jobs_grid == njobs_max ? MOE_JOB_STRIDE_ALL : jobs_grid;
    const bool walk = jobs_grid != njobs_max;
    // 8b-v2: a window of one token has nothing to share, and a type whose payload does not fit the register budget would
    // pay for the share body with spills (wq_tt_max is tuned per type against cuobjdump). Both tests are compile-time.
    const bool share = dec && moe_wshare() != 0 && wq_ready<TA> && T >= 2 && T <= wq_tt_max<TA>();
    const dim3 grid(gx, jobs_grid + sd_rows);
#define FNX_GB(t, wk, sh) gu_sd_body<TA, (t), (wk), (sh)>(grid, s, w, jobs, njobs, y, out, sd, sd_rows, job_stride)
#define FNX_GP(t, wk) gu_sd_pick<TA, (t), (wk)>(grid, s, w, jobs, njobs, y, out, sd, sd_rows, job_stride, share)
#define FNX_GS(t) case t: if (walk) FNX_GP(t, true); else FNX_GP(t, false); break;
    // the wide windows name only the plain body, so the extra roads are compiled for the eight that can take them
#define FNX_GW(t) case t: FNX_GB(t, false, false); break;
    switch (T) {
        FNX_GS(1) FNX_GS(2) FNX_GS(3) FNX_GS(4) FNX_GS(5) FNX_GS(6) FNX_GS(7) FNX_GS(8)
        FNX_GW(9) FNX_GW(10) FNX_GW(11) FNX_GW(12) FNX_GW(13) FNX_GW(14) FNX_GW(15) FNX_GW(16)
        default: throw std::runtime_error("moe gate|up (shared expert): T out of range");
    }
#undef FNX_GW
#undef FNX_GS
#undef FNX_GP
#undef FNX_GB
    // 8b-v2: the probe reports itself later, past the layer's last stamp (moe_probe_flush, from the engine). Its block is
    // one thread, but a launch of it costs 0.13..0.15 ms on a busy stream, and the ruler's gate|up span ends at the stamp
    // that follows these launches - so issuing one here puts that cost inside the very span it measures, and a run with
    // FNX_DEC_PROF=1 reads a gate|up and a down that are each that much slower than the kernel is. What the probe counts
    // is *njobs: the router writes it before any MoE launch of the layer and nothing past here touches it, so waiting for
    // the layer to finish changes no number it reports.
    if (ctr != nullptr)
        moe_probe_hold(njobs, ctr, jobs_grid, gx, w.nrows, (long long) w.row_a, sd.rows,
                       (long long) sd.rows * (sd.ffs + sd.ffs / 8), T, 0);
}

template <GgmlType TA>
void moe_launch(bool down, const MoeW& w, const Job* jobs, const int* njobs, int njobs_max, const void* in, float* out,
                cudaStream_t s, int T, unsigned long long* ctr = nullptr) {
    if (down) {
        if (!unit_ok<TA>(DN_U) || w.ncols / DN_U > DN_MAXB)
            throw std::runtime_error("moe_down: shape or type does not fit the units");
        const int rpb = DN_THREADS / (w.ncols / DN_U), nh = njobs_max * (w.ncols / DN_U);   // njobs_max: the window's pairs
        const int jobs_grid = moe_grid_y(njobs_max), hoist = moe_dn_hoist();
        const dim3 grid((w.nrows + rpb - 1) / rpb, jobs_grid);
        const size_t smem = sizeof(float) * T * DN_THREADS;
        const bool walk = jobs_grid != njobs_max;   // a clamped grid walks its jobs; every job still runs
        // the two 8b knobs are host constants read once, so a capture and all of its replays name one body, and both TP
        // cards name the same one (the tests that set them are pure functions of the shape)
#define FNX_DN(pre, wk, hi) k_moe_down<TA, (pre), (wk), (hi)><<<grid, DN_THREADS, smem, s>>>( \
    w, jobs, njobs, (const float*) in, out, (wk) ? jobs_grid : MOE_JOB_STRIDE_ALL)
        if (T > 8) {
            if (njobs_max > MAXT * TOPK) throw std::runtime_error("moe_down: more pairs than g_moe_hq holds");
            k_moe_h<<<(nh + 7) / 8, 256, 0, s>>>((const float*) in, w.ncols, njobs_max);
            if (walk) { if (hoist) FNX_DN(true, true, true); else FNX_DN(true, true, false); }
            else { if (hoist) FNX_DN(true, false, true); else FNX_DN(true, false, false); }
        } else {
            if (walk) { if (hoist) FNX_DN(false, true, true); else FNX_DN(false, true, false); }
            else { if (hoist) FNX_DN(false, false, true); else FNX_DN(false, false, false); }
        }
#undef FNX_DN
        if (ctr != nullptr)
            moe_probe_hold(njobs, ctr, jobs_grid, (long long) grid.x, w.nrows, (long long) w.row_a, 0, 0, T, 1);
        return;
    }
    // gate|up rows have N columns, where every type's lanes per row come to 32: only that variant is compiled (the
    // others, never used, were 192 of the file's kernels). Q4_K's gate|up has a kernel of its own (moe_q4k.cuh)
    if constexpr (TA == T_Q4_K) {
        throw std::runtime_error("moe gate|up: Q4_K runs gu_q4k_launch");
    } else {
        if (moe_g<TA>(w.ncols) != 32) throw std::runtime_error("moe gate|up: only 32 lanes a row are compiled (rows of N columns)");
        const dim3 grid((w.nrows + MMVQ_THREADS / 32 - 1) / (MMVQ_THREADS / 32), njobs_max);
        gu_launch<TA, 32>(T, grid, s, w, jobs, njobs, (const block_q8_1*) in, out);
        if (ctr != nullptr)   // k_moe_gu keeps one block a job (it has no walk of its own to clamp to)
            moe_probe_hold(njobs, ctr, njobs_max, (long long) grid.x, w.nrows, (long long) w.row_a, 0, 0, T, 0);
    }
}


}  // namespace
