// One weight block decoded once, then dotted with several activation rows (8b-v2: FNX_MOE_WSHARE).
//
// The gate|up kernel walks the same expert weight row once per token of the window: job_rows' kbx loop calls
// vdot<type>() for j = 0..n-1, and each call reads and unpacks that one weight block again. The activation is the part
// that changes with j, and it is small (T rows of q8_1 blocks, hot in L1), so repeating the weight side is pure loss -
// it is why the effective read rate falls as the window grows (measured: T1 155, T2 140, T3 132, T6 99 GB/s).
//
// This header cuts each dot in two: wq_load reads the weight's own bytes and turns them into the values the dot needs
// (the unpacked code words, the type's scale words), and wq_dot reads the q8_1 block of one activation row and finishes
// the dot with them. A caller can then hold one load in registers and run wq_dot for every token of the window.
//
// Bit-for-bit: every wq_dot below is the same text as the matching vec_dot_*_q8_1 in qdot.cuh with the weight-side
// reads lifted out - the same terms, in the same order, with the same operands, and the scale arithmetic written the
// same way (the scale is just a value the weight side produced, so folding it from the stored half gives the same
// float). The dots that go through an _impl helper call that helper with the very arguments qdot.cuh hands it. So the
// sum each token accumulates is the same sequence of fp32 adds as the plain road, and a shared run and a plain run
// write the same bits.
//
// What a load must not do is read bytes the original dot never touched: the loads below are the original's get_int_b2
// / get_int_b4 / table lookups with the same indices, and no wider load replaces them.
//
// The three i-quant dots with a CUDA-only sign expansion (iq3_xxs, iq3_s, iq2_s: __vcmpne4 / __vsub4 as qdot.cuh has
// them) are compiled here only where vdot<>() picks exactly those dots; a HIP build answers through iqdot_hip.cuh's
// fnx_ variants instead, so those types are not ready here and the caller keeps the plain road.
#pragma once

#include "qdot.cuh"

// a type's decoded weight block, and the two halves of the dot. Not ready = the type keeps vdot<> and job_rows.
template <GgmlType type>
struct Wq {
    int unused;   // a payload only the ready specializations have; never read
};

// what one weight block turns into: the code words the dot consumes plus the type's own scale words, and nothing else.
// The counts are the vdr / loop trip counts of the matching vec_dot_*_q8_1, so a payload is exactly what that dot reads
// from the weight side - it is why holding one across the window cannot change a term.
template <> struct Wq<T_Q4_0>   { int v[VDR_Q4_0]; float d; };
template <> struct Wq<T_Q5_1>   { int vl[VDR_Q5_1]; int vh[VDR_Q5_1]; half2 dm; };
template <> struct Wq<T_Q8_0>   { int v[VDR_Q8_0]; float d; };
template <> struct Wq<T_IQ4_NL> { int2 v[VDR_Q4_0]; float dw; };
template <> struct Wq<T_IQ4_XS> { int2 v[4]; int ls; float dw; };
#if !FNX_HIP
template <> struct Wq<T_IQ3_XXS> { int g[8]; int ls; float dw; };
template <> struct Wq<T_IQ3_S>   { int g[8]; int sc; float dw; };
template <> struct Wq<T_IQ2_S>   { int g[8]; int ls0, ls1; float dw; };
#endif
template <GgmlType type>
constexpr bool wq_ready = false;

// how far the shared road unrolls for a type: above this the body stops fitting the register budget and the caller
// keeps the plain road (tuned per type against cuobjdump, see moe.cuh's gu_sd_launch). Kept here so the launcher and
// the compile-time gate can never disagree about which windows name the shared body.
template <GgmlType type>
constexpr int wq_tt_max() {
    return wq_ready<type> ? 4 : 0;
}

// the weight half of one block of row `wr` (block kbx, lane offset kqs)
template <GgmlType type>
__device__ __forceinline__ Wq<type> wq_load(const void* wr, int kbx, int kqs) {
    Wq<type> p;
    if constexpr (type == T_Q4_0) {
        const block_q4_0* bq4 = (const block_q4_0*) wr + kbx;
#pragma unroll
        for (int i = 0; i < VDR_Q4_0; ++i) p.v[i] = get_int_b2(bq4->qs, kqs + i);
        p.d = bq4->d;
    } else if constexpr (type == T_Q5_1) {
        const block_q5_1* bq5 = (const block_q5_1*) wr + kbx;
        const int h = get_int_b4(bq5->qh, 0);
#pragma unroll
        for (int i = 0; i < VDR_Q5_1; ++i) {
            p.vl[i] = get_int_b4(bq5->qs, kqs + i);
            p.vh[i] = h >> (4 * (kqs + i));
        }
        p.dm = bq5->dm;
    } else if constexpr (type == T_Q8_0) {
        const block_q8_0* bq8 = (const block_q8_0*) wr + kbx;
#pragma unroll
        for (int i = 0; i < VDR_Q8_0; ++i) p.v[i] = get_int_b2(bq8->qs, kqs + i);
        p.d = bq8->d;
    } else if constexpr (type == T_IQ4_NL) {
        const block_iq4_nl* bq4 = (const block_iq4_nl*) wr + kbx;
#pragma unroll
        for (int l = 0; l < VDR_Q4_0; ++l) p.v[l] = get_int_from_table_16(get_int_b2(bq4->qs, kqs + l), kvalues_iq4nl);
        p.dw = __half2float(bq4->d);
#if !FNX_HIP
    } else if constexpr (type == T_IQ3_XXS) {
        const block_iq3_xxs* bq3 = (const block_iq3_xxs*) wr + kbx;
        const int2 q3_packed = make_int2(get_int_b2(bq3->qs, kqs), get_int_b2(bq3->qs, kqs + 1));
        const uint8_t* q3 = (const uint8_t*) &q3_packed;
        const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + kqs / 2);
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int2 grid_pos = make_int2(iq3xxs_grid[q3[l0 + 0]], iq3xxs_grid[q3[l0 + 1]]);
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            p.g[l0 + 0] = __vsub4(grid_pos.x ^ signs0, signs0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            p.g[l0 + 1] = __vsub4(grid_pos.y ^ signs1, signs1);
        }
        p.ls = aux32 >> 28;
        p.dw = __half2float(bq3->d);
    } else if constexpr (type == T_IQ3_S) {
        const block_iq3_s* bq3 = (const block_iq3_s*) wr + kbx;
        const int2 qs_packed = make_int2(get_int_b2(bq3->qs, kqs + 0), get_int_b2(bq3->qs, kqs + 1));
        const uint8_t* qs = (const uint8_t*) &qs_packed;
        const int qh = bq3->qh[kqs / 2];
        const int signs_packed_32 = get_int_b2(bq3->signs, kqs / 2);
        const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int2 grid_pos = make_int2(iq3s_grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                            iq3s_grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
            const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
            p.g[l0 + 0] = __vsub4(grid_pos.x ^ signs0, signs0);
            p.g[l0 + 1] = __vsub4(grid_pos.y ^ signs1, signs1);
        }
        p.sc = 1 + 2 * ((bq3->scales[kqs / 4] >> ((kqs << 1) & 0x04)) & 0x0F);
        p.dw = __half2float(bq3->d);
    } else if constexpr (type == T_IQ2_S) {
        const block_iq2_s* bq2 = (const block_iq2_s*) wr + kbx;
        const int qs_packed = get_int_b2(bq2->qs, kqs / 2);
        const uint8_t* qsq = (const uint8_t*) &qs_packed;
        const int qh = bq2->qh[kqs / 2];
        const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + kqs / 2);
        const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int* grid_pos = (const int*) (iq2s_grid + (qsq[l0 / 2] | ((qh << (8 - l0)) & 0x300)));
            const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
            p.g[l0 + 0] = __vsub4(grid_pos[0] ^ signs0, signs0);
            p.g[l0 + 1] = __vsub4(grid_pos[1] ^ signs1, signs1);
        }
        p.ls0 = bq2->scales[kqs / 2] & 0x0F;
        p.ls1 = bq2->scales[kqs / 2] >> 4;
        p.dw = __half2float(bq2->d);
#endif
    } else if constexpr (type == T_IQ4_XS) {
        const block_iq4_xs* bq4 = (const block_iq4_xs*) wr + kbx;
#pragma unroll
        for (int j = 0; j < 4; ++j) p.v[j] = get_int_from_table_16(get_int_b4(bq4->qs, kqs + j), kvalues_iq4nl);
        p.ls = ((bq4->scales_l[kqs / 8] >> (kqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (kqs / 2)) & 0x03) << 4);
        p.dw = __half2float(bq4->d);
    }
    return p;
}

// the activation half: finish the dot of the block loaded above with one q8_1 row's block bq8_1
template <GgmlType type>
__device__ __forceinline__ float wq_dot(const Wq<type>& p, const block_q8_1* __restrict__ bq8_1, int kqs) {
    if constexpr (type == T_Q4_0) {
        int u[2 * VDR_Q4_0];
#pragma unroll
        for (int i = 0; i < VDR_Q4_0; ++i) {
            u[2 * i + 0] = get_int_b4(bq8_1->qs, kqs + i);
            u[2 * i + 1] = get_int_b4(bq8_1->qs, kqs + i + QI4_0);
        }
        return vec_dot_q4_0_q8_1_impl<VDR_Q4_0>(p.v, u, p.d, bq8_1->ds);
    } else if constexpr (type == T_Q5_1) {
        int u[2 * VDR_Q5_1];
#pragma unroll
        for (int i = 0; i < VDR_Q5_1; ++i) {
            u[2 * i + 0] = get_int_b4(bq8_1->qs, kqs + i);
            u[2 * i + 1] = get_int_b4(bq8_1->qs, kqs + i + QI5_1);
        }
        return vec_dot_q5_1_q8_1_impl<VDR_Q5_1>(p.vl, p.vh, u, p.dm, bq8_1->ds);
    } else if constexpr (type == T_Q8_0) {
        int u[VDR_Q8_0];
#pragma unroll
        for (int i = 0; i < VDR_Q8_0; ++i) u[i] = get_int_b4(bq8_1->qs, kqs + i);
        return vec_dot_q8_0_q8_1_impl<float, VDR_Q8_0>(p.v, u, p.d, __low2half(bq8_1->ds));
    } else if constexpr (type == T_IQ4_NL) {
        const int* q8 = (const int*) bq8_1->qs + kqs;
        int sumi = 0;
#pragma unroll
        for (int l = 0; l < VDR_Q4_0; ++l) {
            sumi = qd_dp4a(p.v[l].x, q8[l + 0], sumi);
            sumi = qd_dp4a(p.v[l].y, q8[l + 4], sumi);
        }
        const float d = p.dw * __low2float(bq8_1->ds);
        return d * sumi;
#if !FNX_HIP
    } else if constexpr (type == T_IQ3_XXS) {
        int sumi = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int u0 = get_int_b4(bq8_1[kqs / 2].qs, l0 + 0);
            const int u1 = get_int_b4(bq8_1[kqs / 2].qs, l0 + 1);
            sumi = qd_dp4a(p.g[l0 + 0], u0, sumi);
            sumi = qd_dp4a(p.g[l0 + 1], u1, sumi);
        }
        sumi = (p.ls * sumi + sumi / 2) / 2;
        const float d = p.dw * __low2float(bq8_1[kqs / 2].ds);
        return d * sumi;
    } else if constexpr (type == T_IQ3_S) {
        int sumi = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int u0 = get_int_b4(bq8_1[kqs / 2].qs, l0 + 0);
            const int u1 = get_int_b4(bq8_1[kqs / 2].qs, l0 + 1);
            sumi = qd_dp4a(p.g[l0 + 0], u0, sumi);
            sumi = qd_dp4a(p.g[l0 + 1], u1, sumi);
        }
        sumi *= p.sc;
        const float d = p.dw * __low2float(bq8_1[kqs / 2].ds);
        return d * sumi;
    } else if constexpr (type == T_IQ2_S) {
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const int u0 = get_int_b4(bq8_1[kqs / 2].qs, l0 + 0);
            const int u1 = get_int_b4(bq8_1[kqs / 2].qs, l0 + 1);
            if (l0 < 4) {
                sumi0 = qd_dp4a(p.g[l0 + 0], u0, sumi0);
                sumi0 = qd_dp4a(p.g[l0 + 1], u1, sumi0);
            } else {
                sumi1 = qd_dp4a(p.g[l0 + 0], u0, sumi1);
                sumi1 = qd_dp4a(p.g[l0 + 1], u1, sumi1);
            }
        }
        const int sumi = (sumi0 * p.ls0 + sumi1 * p.ls1 + (sumi0 + sumi1) / 2) / 4;
        const float d = p.dw * __low2float(bq8_1[kqs / 2].ds);
        return d * sumi;
#endif
    } else if constexpr (type == T_IQ4_XS) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = get_int_b4(bq8_1[kqs / 4].qs, j + 0);
            const int u1 = get_int_b4(bq8_1[kqs / 4].qs, j + 4);
            sumi = qd_dp4a(p.v[j].x, u0, sumi);
            sumi = qd_dp4a(p.v[j].y, u1, sumi);
        }
        sumi *= p.ls - 32;
        const float d = p.dw * __low2float(bq8_1[kqs / 4].ds);
        return d * sumi;
    } else {
        return 0.0f;   // not ready: the caller never asks
    }
}

// the types this road can carry, and how far. A type that vdot<> answers but that has no payload above stays false, so
// the launcher's test is a pure function of the type: both TP cards make the same choice, in the same order.
template <> constexpr bool wq_ready<T_Q4_0> = true;
template <> constexpr bool wq_ready<T_Q5_1> = true;
template <> constexpr bool wq_ready<T_Q8_0> = true;
template <> constexpr bool wq_ready<T_IQ4_NL> = true;
template <> constexpr bool wq_ready<T_IQ4_XS> = true;
#if !FNX_HIP
template <> constexpr bool wq_ready<T_IQ3_XXS> = true;
template <> constexpr bool wq_ready<T_IQ3_S> = true;
template <> constexpr bool wq_ready<T_IQ2_S> = true;
#endif
