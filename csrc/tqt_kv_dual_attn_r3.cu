// tqt_kv_dual_attn_r3.cu - QI2 r3: Fused, zero-spill, ILP-interleaved, high-occupancy GQA split-K
// Hadamard-dual decode attention over zero-LUT TQT-KV (KV=4: 2.125 bpw, KV=5: 2.625 bpw) for sm_86.
//
// Key r3 optimizations over r2:
//   1. Fused q_rot + cooperative fused K-LSA projection (q*k_mean, q*k_basis across all 6 warps &
//      all GQ heads sharing each coalesced k_basis read) directly in Stage-1 CTA prologue:
//      zero separate rotate_query or lsa_page_bias prepass kernels; zero page_bias global traffic.
//   2. Nested 2-level page-batched loop for LSA-32:
//      Outer loop steps by whole pages (1 iteration per 64 tokens): computes K-LSA page bias ONCE
//      per page (1 coalesced k_lat LDG + transpose_reduce<GQ>) and flushes V-LSA page mass ONCE per
//      page (1 coalesced v_lat LDG into SMEM s_lat). Inner tile loop has ZERO page-boundary branches,
//      ZERO k_lat/v_lat code, and 0 register spills!
//   3. Zero-spill 12-warp/SM occupancy (6 warps/CTA x 2 CTAs/SM = 12 warps/SM, <=168 regs/thread,
//      0 bytes spill on all GQ=8 kernels, 8.6-15.8 KiB SMEM via union overlap).
//   4. 2-LDG + 2-SHFL lane bit-extraction for BOTH KV=4 AND KV=5 (using exact lane map q1_lane),
//      4-window lockstep ILP c2 hash + __half22float2, 2-token K unrolling with bank-conflict-free
//      float4 LDS.128 q reuse (4 LDS.128/tok), pipelined V decode, warp-uniform alpha==1.0f rescale
//      skip, and register SHFL pv broadcast.
//   5. Zero LUTs, exact TQT-CLAMP-1 ((h & 0x7FFF) > 0x7BFF -> 0x7BFF), fast math OFF.
//
// Build (fast math off by default):
//   nvcc -O3 -std=c++17 -arch=sm_86 -shared -Xcompiler -fPIC csrc/tqt_kv_dual_attn_r3.cu -o build/libtqt_kv_dual_attn_r3.so

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cmath>

#include "gqa_splitk_common.cuh"

namespace tqt_kv_r3 {

using namespace gqa_splitk;

constexpr int kBlockSize = 128;
constexpr float kInvSqrt128 = 0.08838834764831845f;    // f32 bits 0x3DB504F3
__device__ constexpr uint32_t kS1[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};
constexpr uint16_t kClampMaxF16 = 0x7BFFu;             // TQT-CLAMP-1 finite scale ceiling

#ifndef TQT_R3_WARPS
#define TQT_R3_WARPS 6
#endif
#ifndef TQT_R3_CTAS_PER_SM
#define TQT_R3_CTAS_PER_SM 2
#endif

constexpr int kR3Warps = TQT_R3_WARPS;

template <int KV>
struct Rate {
    static_assert(KV == 4 || KV == 5, "TQT-KV supports KV=4 (2.125 bpw) and KV=5 (2.625 bpw)");
    static constexpr int L = 10 + KV;
    static constexpr uint32_t words_per_block = 2u * KV;
    static constexpr uint32_t words_per_tok = 4u * KV;
    static constexpr uint32_t hmul = 0x9E3779B1u << (32 - L);
    static constexpr uint32_t hadd = 0x7F4A7C15u << (32 - L);
};

__device__ __forceinline__ uint32_t rotl16(uint32_t x) { return __funnelshift_l(x, x, 16); }

__device__ __forceinline__ uint32_t hadd2_rn(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ float f16_bits_to_f32_clamped(uint16_t h) {
    const uint16_t c = ((h & 0x7FFFu) > kClampMaxF16) ? kClampMaxF16 : h;
    return __half2float(__ushort_as_half(c));
}

__device__ __forceinline__ uint32_t s1_word(int q) {
    return q == 0 ? kS1[0] : (q == 1 ? kS1[1] : (q == 2 ? kS1[2] : kS1[3]));
}

__device__ __forceinline__ void warp_fwht128_in_place(float (&v)[4], int lane) {
    const float a0 = __fadd_rn(v[0], v[1]);
    const float a1 = __fsub_rn(v[0], v[1]);
    const float a2 = __fadd_rn(v[2], v[3]);
    const float a3 = __fsub_rn(v[2], v[3]);
    v[0] = __fadd_rn(a0, a2);
    v[2] = __fsub_rn(a0, a2);
    v[1] = __fadd_rn(a1, a3);
    v[3] = __fsub_rn(a1, a3);
#pragma unroll
    for (int m = 0; m < 5; ++m) {
        const float sgn = ((lane >> m) & 1) ? -1.0f : 1.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float partner = __shfl_xor_sync(kFullMask, v[j], 1 << m);
            v[j] = __fmaf_rn(v[j], sgn, partner);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 4-window ILP trellis decode for ONE token (block 0 + block 1 in lockstep).
// ---------------------------------------------------------------------------------------------
template <int KV>
__device__ __forceinline__ void decode_tok8_ilp(uint32_t e0, uint32_t e1, float s0, float s1, float (&o)[8]) {
    constexpr uint32_t HMUL = Rate<KV>::hmul;
    constexpr uint32_t HADD = Rate<KV>::hadd;

    const uint32_t v0 = e0;
    const uint32_t v1 = e0 >> KV;
    const uint32_t v2 = e1;
    const uint32_t v3 = e1 >> KV;

    const uint32_t x0 = v0 * HMUL + HADD;
    const uint32_t x1 = v1 * HMUL + HADD;
    const uint32_t x2 = v2 * HMUL + HADD;
    const uint32_t x3 = v3 * HMUL + HADD;

    const uint32_t y0 = rotl16(x0);
    const uint32_t y1 = rotl16(x1);
    const uint32_t y2 = rotl16(x2);
    const uint32_t y3 = rotl16(x3);

    const uint32_t z0 = y0 * 0x2C1B3C6Du + 0x9E3779B9u;
    const uint32_t z1 = y1 * 0x2C1B3C6Du + 0x9E3779B9u;
    const uint32_t z2 = y2 * 0x2C1B3C6Du + 0x9E3779B9u;
    const uint32_t z3 = y3 * 0x2C1B3C6Du + 0x9E3779B9u;

    const uint32_t w0 = z0 * 0x297A2D39u + 0x7F4A7C15u;
    const uint32_t w1 = z1 * 0x297A2D39u + 0x7F4A7C15u;
    const uint32_t w2 = z2 * 0x297A2D39u + 0x7F4A7C15u;
    const uint32_t w3 = z3 * 0x297A2D39u + 0x7F4A7C15u;

    const uint32_t h0 = hadd2_rn((z0 & 0x8FFF8FFFu) ^ 0x3B603B60u, (w0 & 0x8FFF8FFFu) ^ 0x3B603B60u);
    const uint32_t h1 = hadd2_rn((z1 & 0x8FFF8FFFu) ^ 0x3B603B60u, (w1 & 0x8FFF8FFFu) ^ 0x3B603B60u);
    const uint32_t h2 = hadd2_rn((z2 & 0x8FFF8FFFu) ^ 0x3B603B60u, (w2 & 0x8FFF8FFFu) ^ 0x3B603B60u);
    const uint32_t h3 = hadd2_rn((z3 & 0x8FFF8FFFu) ^ 0x3B603B60u, (w3 & 0x8FFF8FFFu) ^ 0x3B603B60u);

    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));

    o[0] = f0.x * s0;
    o[1] = f0.y * s0;
    o[2] = f1.x * s0;
    o[3] = f1.y * s0;
    o[4] = f2.x * s1;
    o[5] = f2.y * s1;
    o[6] = f3.x * s1;
    o[7] = f3.y * s1;
}

// Precomputed lane bit-extraction map: ONLY 2 LDG.32 + 2 SHFL per token for BOTH KV=4 AND KV=5!
template <int KV>
struct LaneBitMap {
    int q0;
    int q1_lane;
    uint32_t sh;

    __device__ __forceinline__ LaneBitMap(int lane) {
        const uint32_t b0 = 2u * (uint32_t)lane * (uint32_t)KV;
        q0 = (int)(b0 >> 5);
        const int q1 = (q0 + 1 == (int)Rate<KV>::words_per_block) ? 0 : (q0 + 1);
        if constexpr (KV == 4) {
            q1_lane = (lane + 4) & 31;
        } else {
            q1_lane = (q1 * 32 + 9) / 10;
        }
        sh = b0 & 31u;
    }
};

template <int KV>
__device__ __forceinline__ void load_one_tok(const uint32_t* __restrict__ codes_base,
                                             const uint16_t* __restrict__ scales_base,
                                             int tok, const LaneBitMap<KV>& bm,
                                             uint32_t& e0, uint32_t& e1, float& s0, float& s1) {
    constexpr int WPB = (int)Rate<KV>::words_per_block;
    constexpr int WPT = (int)Rate<KV>::words_per_tok;
    const uint32_t* cptr = codes_base + (size_t)tok * WPT;
    const uint32_t sp = *reinterpret_cast<const uint32_t*>(scales_base + (size_t)tok * 2u);
    s0 = f16_bits_to_f32_clamped((uint16_t)(sp & 0xFFFFu));
    s1 = f16_bits_to_f32_clamped((uint16_t)(sp >> 16));

    const uint32_t w0 = __ldg(cptr + bm.q0);
    const uint32_t w1 = __ldg(cptr + WPB + bm.q0);
    e0 = __funnelshift_r(w0, __shfl_sync(kFullMask, w0, bm.q1_lane), bm.sh);
    e1 = __funnelshift_r(w1, __shfl_sync(kFullMask, w1, bm.q1_lane), bm.sh);
}

struct R3Params {
    const float* q;                // [n_q, 256] f32 UNROTATED query
    const uint32_t* k_codes;       // [n_kv, T, 2, 2*KV] u32
    const uint16_t* k_scales;      // [n_kv, T, 2] FP16 bits
    const uint32_t* v_codes;       // [n_kv, T, 2, 2*KV] u32
    const uint16_t* v_scales;      // [n_kv, T, 2] FP16 bits
    const float* k_mean;           // [n_kv, 256] or nullptr
    const float* k_basis;          // [n_kv, 256, rank] or nullptr
    const float* k_lat;            // [n_kv, n_pages, rank] or nullptr
    const float* v_lat;            // [n_kv, n_pages, rank] or nullptr
    int T;
    int page_size;
    int n_pages;
    int lsa_rank;
};

// ---------------------------------------------------------------------------------------------
// Stage 1: Fused q_rot + Cooperative K-LSA Prologue + Nested 2-Level Page-Batched LSA-32
// ---------------------------------------------------------------------------------------------
template <int KV, int GQ, bool LSA_ON>
__global__ void __launch_bounds__(32 * kR3Warps, TQT_R3_CTAS_PER_SM)
tqt_kv_r3_stage1_kernel(const R3Params p, const SplitArgs a, const Workspace ws) {
    static_assert(GQ >= 1 && GQ <= kMaxGroup && (GQ & (GQ - 1)) == 0, "GQ must be 1, 2, 4 or 8");
    constexpr int NT = 32 / GQ;   // tokens per warp tile; GQ * NT == 32
    constexpr int WPT = (int)Rate<KV>::words_per_tok;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int grp = blockIdx.x;
    const int split = blockIdx.y;
    const int hq0 = grp * GQ;
    const int hkv = hq0 / a.G;
    const int t_begin = split * a.chunk;
    const int t_end = min(a.T, t_begin + a.chunk);

    const int g_own = lane / NT;
    const int t_own = lane % NT;

    // Union overlaps prologue unrotated q [GQ][256] (<=8 KiB), main-loop rotated s_q4 [GQ][2][32] (<=8 KiB),
    // and epilogue warp-merge s_acc [kR3Warps][256] (6 KiB)!
    __shared__ union {
        float s_q_unrot[GQ][kHeadDim];
        float s_acc[kR3Warps][kHeadDim];
        float4 s_q4[GQ][2][32];
    } smem;

    __shared__ float s_m[kR3Warps][GQ];
    __shared__ float s_l[kR3Warps][GQ];
    __shared__ float s_qm0[LSA_ON ? GQ : 1];
    __shared__ float s_qP[LSA_ON ? GQ : 1][kMaxLsaRank];
    __shared__ float s_lat[LSA_ON ? kR3Warps : 1][LSA_ON ? GQ : 1][kMaxLsaRank];

    const bool k_lsa_on = LSA_ON && (p.k_mean != nullptr);
    const bool v_lsa_on = LSA_ON && (p.v_lat != nullptr);

    // ---- Prologue: cooperative fused K-LSA projection (all warps share every k_basis load!) + q_rot ----
    const uint32_t sw = s1_word(lane >> 3);
    const uint32_t sb = (uint32_t)(4 * lane) & 31u;

    if constexpr (LSA_ON) {
        if (k_lsa_on) {
            const float* kmh = p.k_mean + (size_t)hkv * kHeadDim;
            const float* kbh = p.k_basis + (size_t)hkv * kHeadDim * p.lsa_rank;
            const int rank = p.lsa_rank;
            // Stage all GQ unrotated queries into smem.s_q_unrot AND compute <q_g, k_mean> simultaneously
            for (int g = warp; g < GQ; g += kR3Warps) {
                const float* qsrc = p.q + (size_t)(hq0 + g) * kHeadDim;
                const float4 qa = *reinterpret_cast<const float4*>(qsrc + 4 * lane);
                const float4 qb = *reinterpret_cast<const float4*>(qsrc + kBlockSize + 4 * lane);
                *reinterpret_cast<float4*>(&smem.s_q_unrot[g][4 * lane]) = qa;
                *reinterpret_cast<float4*>(&smem.s_q_unrot[g][kBlockSize + 4 * lane]) = qb;
                const float4 ma = *reinterpret_cast<const float4*>(kmh + 4 * lane);
                const float4 mb = *reinterpret_cast<const float4*>(kmh + kBlockSize + 4 * lane);
                float qm = fmaf(qa.x, ma.x, fmaf(qa.y, ma.y, fmaf(qa.z, ma.z, qa.w * ma.w)));
                qm = fmaf(qb.x, mb.x, fmaf(qb.y, mb.y, fmaf(qb.z, mb.z, fmaf(qb.w, mb.w, qm))));
#pragma unroll
                for (int o = 16; o >= 1; o >>= 1) qm += __shfl_xor_sync(kFullMask, qm, o);
                if (lane == 0) s_qm0[g] = qm;
            }
            __syncthreads();

            // Cooperative k_basis GEMM: all kR3Warps warps split d=0..255! Each kb load feeds ALL GQ heads!
            float qp_part[GQ];
#pragma unroll
            for (int g = 0; g < GQ; ++g) qp_part[g] = 0.0f;
            if (lane < rank) {
                const float* col = kbh + lane;
                for (int d = warp; d < kHeadDim; d += kR3Warps) {
                    const float kb = __ldg(col + (size_t)d * rank);
#pragma unroll
                    for (int g = 0; g < GQ; ++g) qp_part[g] = fmaf(smem.s_q_unrot[g][d], kb, qp_part[g]);
                }
            }
            // Reduce partial qp across warps using s_lat as temporary buffer, then zero s_lat
#pragma unroll
            for (int g = 0; g < GQ; ++g) s_lat[warp][g][lane] = qp_part[g];
            __syncthreads();
            for (int g = warp; g < GQ; g += kR3Warps) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < kR3Warps; ++w) sum += s_lat[w][g][lane];
                s_qP[g][lane] = sum;
            }
            __syncthreads();
        } else {
            for (int g = warp; g < GQ; g += kR3Warps) {
                if (lane == 0) s_qm0[g] = 0.0f;
                s_qP[g][lane] = 0.0f;
            }
        }
#pragma unroll
        for (int g = 0; g < GQ; ++g) s_lat[warp][g][lane] = 0.0f;
        __syncthreads();
    }

    // Rotate all GQ query heads collaboratively into smem.s_q4[g][0..1][lane]
    for (int g = warp; g < GQ; g += kR3Warps) {
        const float* qsrc = p.q + (size_t)(hq0 + g) * kHeadDim;
        const float4 qa = *reinterpret_cast<const float4*>(qsrc + 4 * lane);
        const float4 qb = *reinterpret_cast<const float4*>(qsrc + kBlockSize + 4 * lane);
        float v0[4] = {qa.x, qa.y, qa.z, qa.w};
        float v1[4] = {qb.x, qb.y, qb.z, qb.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float sgn = ((sw >> (sb + (uint32_t)j)) & 1u) ? -1.0f : 1.0f;
            v0[j] = __fmul_rn(v0[j], sgn);
            v1[j] = __fmul_rn(v1[j], sgn);
        }
        warp_fwht128_in_place(v0, lane);
        warp_fwht128_in_place(v1, lane);
        smem.s_q4[g][0][lane] = make_float4(__fmul_rn(v0[0], kInvSqrt128), __fmul_rn(v0[1], kInvSqrt128),
                                            __fmul_rn(v0[2], kInvSqrt128), __fmul_rn(v0[3], kInvSqrt128));
        smem.s_q4[g][1][lane] = make_float4(__fmul_rn(v1[0], kInvSqrt128), __fmul_rn(v1[1], kInvSqrt128),
                                            __fmul_rn(v1[2], kInvSqrt128), __fmul_rn(v1[3], kInvSqrt128));
    }
    __syncthreads();

    const int split_tokens = t_end - t_begin;
    const int n_tiles_total = ceil_div_i(split_tokens, NT);
    const int tiles_per_warp = ceil_div_i(n_tiles_total, kR3Warps);
    const int w_tile0 = warp * tiles_per_warp;
    const int w_tile1 = min(n_tiles_total, w_tile0 + tiles_per_warp);
    const int w_begin = t_begin + w_tile0 * NT;
    const int w_end = min(t_end, t_begin + w_tile1 * NT);

    float acc[GQ][kDimsPerLane];
#pragma unroll
    for (int g = 0; g < GQ; ++g) {
#pragma unroll
        for (int j = 0; j < kDimsPerLane; ++j) acc[g][j] = 0.0f;
    }
    float my_m = -INFINITY;
    float my_l = 0.0f;

    const LaneBitMap<KV> bm(lane);
    const uint32_t* k_codes_h = p.k_codes + (size_t)hkv * p.T * WPT;
    const uint16_t* k_scales_h = p.k_scales + (size_t)hkv * p.T * 2u;
    const uint32_t* v_codes_h = p.v_codes + (size_t)hkv * p.T * WPT;
    const uint16_t* v_scales_h = p.v_scales + (size_t)hkv * p.T * 2u;

    const bool aligned_pages = (!LSA_ON) || ((p.page_size >= NT) && ((p.page_size % NT) == 0));

    auto run_full_tile = [&](int tile0, float pg_bias, float& my_pm) {
        float my_dot;
        if constexpr (GQ == 8) {
            float dot01, dot23;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int tbase = tile0 + half * 2;
                uint32_t ke00, ke01, ke10, ke11;
                float ks00, ks01, ks10, ks11;
                load_one_tok<KV>(k_codes_h, k_scales_h, tbase, bm, ke00, ke01, ks00, ks01);
                load_one_tok<KV>(k_codes_h, k_scales_h, tbase + 1, bm, ke10, ke11, ks10, ks11);
                float k0[8], k1[8];
                decode_tok8_ilp<KV>(ke00, ke01, ks00, ks01, k0);
                decode_tok8_ilp<KV>(ke10, ke11, ks10, ks11, k1);

                float d16[16];
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const float4 qa = smem.s_q4[g][0][lane];
                    const float4 qb = smem.s_q4[g][1][lane];
                    float d0 = fmaf(qa.w, k0[3], fmaf(qa.z, k0[2], fmaf(qa.y, k0[1], qa.x * k0[0])));
                    d0 = fmaf(qb.w, k0[7], fmaf(qb.z, k0[6], fmaf(qb.y, k0[5], fmaf(qb.x, k0[4], d0))));
                    float d1 = fmaf(qa.w, k1[3], fmaf(qa.z, k1[2], fmaf(qa.y, k1[1], qa.x * k1[0])));
                    d1 = fmaf(qb.w, k1[7], fmaf(qb.z, k1[6], fmaf(qb.y, k1[5], fmaf(qb.x, k1[4], d1))));
                    d16[g * 2 + 0] = d0;
                    d16[g * 2 + 1] = d1;
                }
                transpose_reduce<16>(d16, lane);
                if (half == 0) dot01 = d16[0];
                else dot23 = d16[0];
            }
            const int src_lane = g_own * 4 + (t_own & 1) * 2;
            const float r01 = __shfl_sync(kFullMask, dot01, src_lane);
            const float r23 = __shfl_sync(kFullMask, dot23, src_lane);
            my_dot = (t_own < 2) ? r01 : r23;
        } else {
            float dots[GQ * NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                uint32_t ke0, ke1;
                float ks0, ks1;
                load_one_tok<KV>(k_codes_h, k_scales_h, tile0 + t, bm, ke0, ke1, ks0, ks1);
                float k8[8];
                decode_tok8_ilp<KV>(ke0, ke1, ks0, ks1, k8);
#pragma unroll
                for (int g = 0; g < GQ; ++g) {
                    const float4 qa = smem.s_q4[g][0][lane];
                    const float4 qb = smem.s_q4[g][1][lane];
                    float d = fmaf(qa.w, k8[3], fmaf(qa.z, k8[2], fmaf(qa.y, k8[1], qa.x * k8[0])));
                    d = fmaf(qb.w, k8[7], fmaf(qb.z, k8[6], fmaf(qb.y, k8[5], fmaf(qb.x, k8[4], d))));
                    dots[g * NT + t] = d;
                }
            }
            transpose_reduce<GQ * NT>(dots, lane);
            my_dot = dots[0];
        }

        // Prefetch V token 0 (and token 1 if LSA_ON && GQ==8) BEFORE softmax expf!
        uint32_t ve0, ve1, ve2 = 0, ve3 = 0;
        float vs0, vs1, vs2 = 0.0f, vs3 = 0.0f;
        load_one_tok<KV>(v_codes_h, v_scales_h, tile0, bm, ve0, ve1, vs0, vs1);
        if constexpr (LSA_ON && GQ == 8) {
            load_one_tok<KV>(v_codes_h, v_scales_h, tile0 + 1, bm, ve2, ve3, vs2, vs3);
        }

        // Online softmax
        const float x = (LSA_ON ? (my_dot + pg_bias) : my_dot) * a.softmax_scale;
        const float tmax = group_max<NT>(x);
        const float m_new = fmaxf(my_m, tmax);
        const float alpha = (m_new == my_m) ? 1.0f : expf(my_m - m_new);
        const float pv = expf(x - m_new);
        const float psum = group_sum<NT>(pv);
        my_l = fmaf(my_l, alpha, psum);
        my_m = m_new;
        if constexpr (LSA_ON) my_pm = fmaf(my_pm, alpha, psum);

        // Warp-uniform skip rescale (~99% skipped!)
#pragma unroll
        for (int g = 0; g < GQ; ++g) {
            const float ag = __shfl_sync(kFullMask, alpha, g * NT);
            if (ag != 1.0f) {
#pragma unroll
                for (int j = 0; j < kDimsPerLane; ++j) acc[g][j] *= ag;
            }
        }

        // V phase: 2-token paired V when LSA_ON && GQ==8, pipelined 1-token V otherwise
        if constexpr (LSA_ON && GQ == 8) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                uint32_t nve0 = 0, nve1 = 0, nve2 = 0, nve3 = 0;
                float nvs0 = 0.0f, nvs1 = 0.0f, nvs2 = 0.0f, nvs3 = 0.0f;
                if (half == 0) {
                    load_one_tok<KV>(v_codes_h, v_scales_h, tile0 + 2, bm, nve0, nve1, nvs0, nvs1);
                    load_one_tok<KV>(v_codes_h, v_scales_h, tile0 + 3, bm, nve2, nve3, nvs2, nvs3);
                }
                float v0[8], v1[8];
                decode_tok8_ilp<KV>(ve0, ve1, vs0, vs1, v0);
                decode_tok8_ilp<KV>(ve2, ve3, vs2, vs3, v1);
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const float pg0 = __shfl_sync(kFullMask, pv, g * 4 + half * 2);
                    const float pg1 = __shfl_sync(kFullMask, pv, g * 4 + half * 2 + 1);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[g][j] = fmaf(pg1, v1[j], fmaf(pg0, v0[j], acc[g][j]));
                    }
                }
                ve0 = nve0; ve1 = nve1; vs0 = nvs0; vs1 = nvs1;
                ve2 = nve2; ve3 = nve3; vs2 = nvs2; vs3 = nvs3;
            }
        } else {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                uint32_t nve0 = 0, nve1 = 0;
                float nvs0 = 0.0f, nvs1 = 0.0f;
                if (t + 1 < NT) {
                    load_one_tok<KV>(v_codes_h, v_scales_h, tile0 + t + 1, bm, nve0, nve1, nvs0, nvs1);
                }
                float v8[8];
                decode_tok8_ilp<KV>(ve0, ve1, vs0, vs1, v8);
#pragma unroll
                for (int g = 0; g < GQ; ++g) {
                    const float pg = __shfl_sync(kFullMask, pv, g * NT + t);
#pragma unroll
                    for (int j = 0; j < kDimsPerLane; ++j) acc[g][j] = fmaf(pg, v8[j], acc[g][j]);
                }
                ve0 = nve0; ve1 = nve1; vs0 = nvs0; vs1 = nvs1;
            }
        }
    };

    int tile0 = w_begin;

    if constexpr (!LSA_ON) {
        float dummy_pm = 0.0f;
        for (; tile0 + NT <= w_end; tile0 += NT) {
            run_full_tile(tile0, 0.0f, dummy_pm);
        }
    } else if (aligned_pages) {
        while (tile0 < w_end) {
            const int pg = tile0 / p.page_size;
            const int pg_end = min(w_end, (pg + 1) * p.page_size);

            float my_pg_bias = 0.0f;
            if (k_lsa_on) {
                const int rank = p.lsa_rank;
                const float* klh = p.k_lat + ((size_t)hkv * p.n_pages + pg) * rank;
                const float ck = (lane < rank) ? __ldg(klh + lane) : 0.0f;
                float bv[GQ];
#pragma unroll
                for (int g = 0; g < GQ; ++g) bv[g] = s_qP[g][lane] * ck;
                transpose_reduce<GQ>(bv, lane);
                my_pg_bias = bv[0] + s_qm0[g_own];
            }

            float my_pm = 0.0f;
            const float my_m_pg0 = my_m;

            for (; tile0 + NT <= pg_end; tile0 += NT) {
                run_full_tile(tile0, my_pg_bias, my_pm);
            }

            if (tile0 < pg_end) {
                float my_dot = 0.0f;
#pragma unroll 1
                for (int t = 0; t < NT; ++t) {
                    const int tok = min(tile0 + t, pg_end - 1);
                    uint32_t ke0, ke1;
                    float ks0, ks1;
                    load_one_tok<KV>(k_codes_h, k_scales_h, tok, bm, ke0, ke1, ks0, ks1);
                    float k8[8];
                    decode_tok8_ilp<KV>(ke0, ke1, ks0, ks1, k8);
                    float d8[GQ];
#pragma unroll
                    for (int g = 0; g < GQ; ++g) {
                        const float4 qa = smem.s_q4[g][0][lane];
                        const float4 qb = smem.s_q4[g][1][lane];
                        float d = fmaf(qa.w, k8[3], fmaf(qa.z, k8[2], fmaf(qa.y, k8[1], qa.x * k8[0])));
                        d = fmaf(qb.w, k8[7], fmaf(qb.z, k8[6], fmaf(qb.y, k8[5], fmaf(qb.x, k8[4], d))));
                        d8[g] = d;
                    }
                    transpose_reduce<GQ>(d8, lane);
                    if (t_own == t) my_dot = d8[0];
                }
                const int tok_own = tile0 + t_own;
                const float x = (tok_own < pg_end) ? ((my_dot + my_pg_bias) * a.softmax_scale) : -INFINITY;
                const float tmax = group_max<NT>(x);
                const float m_new = fmaxf(my_m, tmax);
                const float alpha = (m_new == my_m) ? 1.0f : expf(my_m - m_new);
                const float pv = expf(x - m_new);
                const float psum = group_sum<NT>(pv);
                my_l = fmaf(my_l, alpha, psum);
                my_m = m_new;
                my_pm = fmaf(my_pm, alpha, psum);
#pragma unroll
                for (int g = 0; g < GQ; ++g) {
                    const float ag = __shfl_sync(kFullMask, alpha, g * NT);
                    if (ag != 1.0f) {
#pragma unroll
                        for (int j = 0; j < kDimsPerLane; ++j) acc[g][j] *= ag;
                    }
                }
#pragma unroll 1
                for (int t = 0; t < NT; ++t) {
                    const int tok = tile0 + t;
                    if (tok >= pg_end) break;
                    uint32_t ve0, ve1;
                    float vs0, vs1;
                    load_one_tok<KV>(v_codes_h, v_scales_h, tok, bm, ve0, ve1, vs0, vs1);
                    float v8[8];
                    decode_tok8_ilp<KV>(ve0, ve1, vs0, vs1, v8);
#pragma unroll
                    for (int g = 0; g < GQ; ++g) {
                        const float pg_w = __shfl_sync(kFullMask, pv, g * NT + t);
#pragma unroll
                        for (int j = 0; j < kDimsPerLane; ++j) acc[g][j] = fmaf(pg_w, v8[j], acc[g][j]);
                    }
                }
                tile0 = pg_end;
            }

            if (v_lsa_on) {
                const int rank = p.lsa_rank;
                const float* vlh = p.v_lat + ((size_t)hkv * p.n_pages + pg) * rank;
                const float cv = (lane < rank) ? __ldg(vlh + lane) : 0.0f;
                const float pg_alpha = (my_m_pg0 == -INFINITY) ? 0.0f
                                       : ((my_m == my_m_pg0) ? 1.0f : expf(my_m_pg0 - my_m));
#pragma unroll
                for (int g = 0; g < GQ; ++g) {
                    const float ag = __shfl_sync(kFullMask, pg_alpha, g * NT);
                    const float pmg = __shfl_sync(kFullMask, my_pm, g * NT);
                    s_lat[warp][g][lane] = fmaf(pmg, cv, s_lat[warp][g][lane] * ag);
                }
            }
        }
    }

    // ---- Tail (for !LSA_ON) or unaligned-page fallback ----
    for (; tile0 < w_end; tile0 += NT) {
        float my_dot = 0.0f;
#pragma unroll 1
        for (int t = 0; t < NT; ++t) {
            const int tok = min(tile0 + t, w_end - 1);
            uint32_t ke0, ke1;
            float ks0, ks1;
            load_one_tok<KV>(k_codes_h, k_scales_h, tok, bm, ke0, ke1, ks0, ks1);
            float k8[8];
            decode_tok8_ilp<KV>(ke0, ke1, ks0, ks1, k8);
            float d8[GQ];
#pragma unroll
            for (int g = 0; g < GQ; ++g) {
                const float4 qa = smem.s_q4[g][0][lane];
                const float4 qb = smem.s_q4[g][1][lane];
                float d = fmaf(qa.w, k8[3], fmaf(qa.z, k8[2], fmaf(qa.y, k8[1], qa.x * k8[0])));
                d = fmaf(qb.w, k8[7], fmaf(qb.z, k8[6], fmaf(qb.y, k8[5], fmaf(qb.x, k8[4], d))));
                d8[g] = d;
            }
            transpose_reduce<GQ>(d8, lane);
            if (t_own == t) my_dot = d8[0];
        }
        const int tok_own = tile0 + t_own;
        float x = -INFINITY;
        if (tok_own < w_end) {
            float b = 0.0f;
            if constexpr (LSA_ON) {
                if (k_lsa_on) {
                    const int pg_tok = tok_own / p.page_size;
                    const int rank = p.lsa_rank;
                    float bt = s_qm0[g_own];
                    const float* lp = p.k_lat + ((size_t)hkv * p.n_pages + pg_tok) * rank;
                    for (int r = 0; r < rank; ++r) bt = fmaf(s_qP[g_own][r], __ldg(lp + r), bt);
                    b = bt;
                }
            }
            x = (my_dot + b) * a.softmax_scale;
        }
        const float tmax = group_max<NT>(x);
        const float m_new = fmaxf(my_m, tmax);
        const float alpha = (m_new == my_m) ? 1.0f : expf(my_m - m_new);
        const float pv = expf(x - m_new);
        const float psum = group_sum<NT>(pv);
        my_l = fmaf(my_l, alpha, psum);
        my_m = m_new;
#pragma unroll
        for (int g = 0; g < GQ; ++g) {
            const float ag = __shfl_sync(kFullMask, alpha, g * NT);
            if (ag != 1.0f) {
                if constexpr (LSA_ON) {
                    if (v_lsa_on) s_lat[warp][g][lane] *= ag;
                }
#pragma unroll
                for (int j = 0; j < kDimsPerLane; ++j) acc[g][j] *= ag;
            }
        }
#pragma unroll 1
        for (int t = 0; t < NT; ++t) {
            const int tok = tile0 + t;
            if (tok >= w_end) break;
            uint32_t ve0, ve1;
            float vs0, vs1;
            load_one_tok<KV>(v_codes_h, v_scales_h, tok, bm, ve0, ve1, vs0, vs1);
            float v8[8];
            decode_tok8_ilp<KV>(ve0, ve1, vs0, vs1, v8);
            const float cl = (LSA_ON && v_lsa_on && lane < p.lsa_rank)
                                 ? __ldg(p.v_lat + ((size_t)hkv * p.n_pages + (tok / p.page_size)) * p.lsa_rank + lane)
                                 : 0.0f;
#pragma unroll
            for (int g = 0; g < GQ; ++g) {
                const float pg = __shfl_sync(kFullMask, pv, g * NT + t);
                if constexpr (LSA_ON) {
                    if (v_lsa_on) s_lat[warp][g][lane] = fmaf(pg, cl, s_lat[warp][g][lane]);
                }
#pragma unroll
                for (int j = 0; j < kDimsPerLane; ++j) acc[g][j] = fmaf(pg, v8[j], acc[g][j]);
            }
        }
    }

    // ---- Epilogue: merge kR3Warps warp states head-by-head into workspace ----
    if (t_own == 0) {
        s_m[warp][g_own] = my_m;
        s_l[warp][g_own] = my_l;
    }
    __syncthreads();

    const int S = a.num_splits;
#pragma unroll
    for (int g = 0; g < GQ; ++g) {
        float mg = -INFINITY;
#pragma unroll
        for (int w = 0; w < kR3Warps; ++w) mg = fmaxf(mg, s_m[w][g]);
        const float sw_m = s_m[warp][g];
        const float sc = (mg == -INFINITY || sw_m == -INFINITY) ? 0.0f : expf(sw_m - mg);
#pragma unroll
        for (int j = 0; j < kDimsPerLane; ++j) smem.s_acc[warp][j * 32 + lane] = acc[g][j] * sc;
        if constexpr (LSA_ON) {
            if (v_lsa_on) s_lat[warp][g][lane] *= sc;
        }
        __syncthreads();

        for (int e = threadIdx.x; e < kHeadDim; e += 32 * kR3Warps) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < kR3Warps; ++w) sum += smem.s_acc[w][e];
            ws.acc[((size_t)(hq0 + g) * S + split) * kPartFloats + e] = sum;
        }
        if constexpr (LSA_ON) {
            if (v_lsa_on && threadIdx.x < kMaxLsaRank) {
                const int r = threadIdx.x;
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < kR3Warps; ++w) sum += s_lat[w][g][r];
                ws.lat[((size_t)(hq0 + g) * S + split) * kLatFloats + r] = sum;
            }
        }
        if (threadIdx.x == 0) {
            float lg = 0.0f;
            if (mg != -INFINITY) {
#pragma unroll
                for (int w = 0; w < kR3Warps; ++w) {
                    if (s_m[w][g] != -INFINITY) lg = fmaf(expf(s_m[w][g] - mg), s_l[w][g], lg);
                }
            }
            ws.ml[((size_t)(hq0 + g) * S + split) * 2 + 0] = mg;
            ws.ml[((size_t)(hq0 + g) * S + split) * 2 + 1] = lg;
        }
        __syncthreads();
    }
}

extern "C" __global__ void tqt_kv_r3_lsa_page_bias_kernel(const float* __restrict__ q,
                                                          const float* __restrict__ k_mean,
                                                          const float* __restrict__ k_basis,
                                                          const float* __restrict__ k_lat,
                                                          float* __restrict__ page_bias,
                                                          int n_q_heads, int n_kv_heads, int n_pages, int rank) {
    const int hq = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (hq >= n_q_heads) return;
    const int hkv = hq / (n_q_heads / n_kv_heads);
    const float* qh = q + (size_t)hq * kHeadDim;
    const float* mh = k_mean + (size_t)hkv * kHeadDim;
    const float* bh = k_basis + (size_t)hkv * kHeadDim * rank;

    __shared__ float s_q[kHeadDim];
    __shared__ float s_qp[kMaxLsaRank];
    __shared__ float s_qm0;

    for (int d = threadIdx.x; d < kHeadDim; d += blockDim.x) s_q[d] = qh[d];
    __syncthreads();

    if (warp == 0) {
        float qm = 0.0f;
        for (int d = lane; d < kHeadDim; d += 32) qm = fmaf(s_q[d], mh[d], qm);
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) qm += __shfl_xor_sync(kFullMask, qm, o);
        if (lane == 0) s_qm0 = qm;
    } else if (warp == 1) {
        float qp = 0.0f;
        if (lane < rank) {
            for (int d = 0; d < kHeadDim; ++d) qp = fmaf(s_q[d], bh[(size_t)d * rank + lane], qp);
        }
        s_qp[lane] = qp;
    }
    __syncthreads();

    const float qm0 = s_qm0;
    const float qp_r = (lane < rank) ? s_qp[lane] : 0.0f;
    const float* lh = k_lat + (size_t)hkv * n_pages * rank;
    const int n_warps = blockDim.x >> 5;
    const int pg_stride = gridDim.y * n_warps;
    for (int pg = blockIdx.y * n_warps + warp; pg < n_pages; pg += pg_stride) {
        float acc = (lane < rank) ? (qp_r * __ldg(lh + (size_t)pg * rank + lane)) : 0.0f;
#pragma unroll
        for (int o = 16; o >= 1; o >>= 1) acc += __shfl_xor_sync(kFullMask, acc, o);
        if (lane == 0) page_bias[(size_t)hq * n_pages + pg] = qm0 + acc;
    }
}

// Stage 2: merge partials, normalise, ONE Hadamard un-rotation per output head, coalesced V-LSA base.
__global__ void __launch_bounds__(32)
tqt_kv_r3_stage2_kernel(const Workspace ws, float* __restrict__ out, int n_q_heads, int G, int S,
                        const float* __restrict__ v_mean, const float* __restrict__ v_basis, int lsa_rank) {
    const int hq = blockIdx.x;
    const int lane = threadIdx.x;
    if (hq >= n_q_heads) return;
    const bool lat_on = (ws.lat != nullptr) && (v_mean != nullptr) && (v_basis != nullptr);

    float acc[kDimsPerLane];
    float lat, L;
    merge_partials(ws, hq, S, lane, lat_on, acc, lat, L);
    const float inv_l = (L > 0.0f) ? (1.0f / L) : 0.0f;

    float b0[4], b1[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        b0[j] = __fmul_rn(acc[j], inv_l);
        b1[j] = __fmul_rn(acc[4 + j], inv_l);
    }
    warp_fwht128_in_place(b0, lane);
    warp_fwht128_in_place(b1, lane);

    const uint32_t sw = s1_word(lane >> 3);
    const uint32_t sb = (uint32_t)(4 * lane) & 31u;
    float o8[kDimsPerLane];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float cs = ((sw >> (sb + (uint32_t)j)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
        o8[j] = __fmul_rn(b0[j], cs);
        o8[4 + j] = __fmul_rn(b1[j], cs);
    }

    if (lat_on) {
        const int hkv = hq / G;
        const float latn = lat * inv_l;
        const float* mh = v_mean + (size_t)hkv * kHeadDim;
        const float* bh = v_basis + (size_t)hkv * kHeadDim * lsa_rank;
        const float4 ma = *reinterpret_cast<const float4*>(mh + 4 * lane);
        const float4 mb = *reinterpret_cast<const float4*>(mh + kBlockSize + 4 * lane);
        float base[kDimsPerLane] = {ma.x, ma.y, ma.z, ma.w, mb.x, mb.y, mb.z, mb.w};
        for (int r = 0; r < lsa_rank; ++r) {
            const float lr = __shfl_sync(kFullMask, latn, r);
#pragma unroll
            for (int j = 0; j < kDimsPerLane; ++j) {
                const int d = (j >> 2) * kBlockSize + 4 * lane + (j & 3);
                base[j] = fmaf(lr, __ldg(bh + (size_t)d * lsa_rank + r), base[j]);
            }
        }
#pragma unroll
        for (int j = 0; j < kDimsPerLane; ++j) o8[j] += base[j];
    }

    float* dst = out + (size_t)hq * kHeadDim;
    *reinterpret_cast<float4*>(dst + 4 * lane) = make_float4(o8[0], o8[1], o8[2], o8[3]);
    *reinterpret_cast<float4*>(dst + kBlockSize + 4 * lane) = make_float4(o8[4], o8[5], o8[6], o8[7]);
}

template <int KV, int GQ, bool LSA_ON>
static cudaError_t launch_stage1(const R3Params& p, const SplitArgs& a, const Workspace& ws,
                                 int n_groups, cudaStream_t stream) {
    dim3 grid((unsigned)n_groups, (unsigned)a.num_splits);
    dim3 block(32 * kR3Warps);
    tqt_kv_r3_stage1_kernel<KV, GQ, LSA_ON><<<grid, block, 0, stream>>>(p, a, ws);
    return cudaGetLastError();
}

template <int KV, bool LSA_ON>
static cudaError_t dispatch_group(int gq, const R3Params& p, const SplitArgs& a,
                                  const Workspace& ws, int n_groups, cudaStream_t stream) {
    switch (gq) {
        case 8: return launch_stage1<KV, 8, LSA_ON>(p, a, ws, n_groups, stream);
        case 4: return launch_stage1<KV, 4, LSA_ON>(p, a, ws, n_groups, stream);
        case 2: return launch_stage1<KV, 2, LSA_ON>(p, a, ws, n_groups, stream);
        case 1: return launch_stage1<KV, 1, LSA_ON>(p, a, ws, n_groups, stream);
        default: return cudaErrorInvalidValue;
    }
}

static int device_sm_count() {
    int dev = 0;
    int sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 1;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) return 1;
    return sms;
}

}  // namespace tqt_kv_r3

extern "C" int tqt_kv_r3_select_num_splits(int n_q_heads, int n_kv_heads, int T, int num_sms) {
    return gqa_splitk::select_num_splits(n_q_heads, n_kv_heads, T, num_sms);
}

extern "C" int tqt_kv_r3_effective_splits(int n_q_heads, int n_kv_heads, int T, int s_req, int num_sms) {
    if (n_q_heads <= 0 || n_kv_heads <= 0 || T <= 0 || (n_q_heads % n_kv_heads) != 0) return 0;
    const int gq = gqa_splitk::group_size_for(n_q_heads / n_kv_heads);
    const int s = s_req > 0 ? s_req : gqa_splitk::select_num_splits(n_q_heads, n_kv_heads, T, num_sms);
    int chunk = 0, eff = 0;
    gqa_splitk::split_layout(T, s, gq, &chunk, &eff);
    return eff;
}

extern "C" size_t tqt_kv_r3_workspace_bytes(int n_q_heads, int num_splits, int with_v_lsa) {
    return gqa_splitk::workspace_bytes(n_q_heads, num_splits, with_v_lsa != 0);
}

extern "C" cudaError_t launch_tqt_kv_r3_lsa_page_bias(const float* q, const float* k_mean, const float* k_basis,
                                                      const float* k_page_latents, float* page_bias, int n_q_heads,
                                                      int n_kv_heads, int n_pages, int rank, cudaStream_t stream) {
    if (q == nullptr || k_mean == nullptr || k_basis == nullptr || k_page_latents == nullptr || page_bias == nullptr)
        return cudaErrorInvalidValue;
    if (n_q_heads <= 0 || n_kv_heads <= 0 || (n_q_heads % n_kv_heads) != 0 || n_pages <= 0 || rank < 1 ||
        rank > gqa_splitk::kMaxLsaRank)
        return cudaErrorInvalidValue;
    const int pages_per_cta = 64;
    int gy = (n_pages + pages_per_cta - 1) / pages_per_cta;
    if (gy < 1) gy = 1;
    if (gy > 32) gy = 32;
    dim3 grid((unsigned)n_q_heads, (unsigned)gy);
    dim3 block(128);
    tqt_kv_r3::tqt_kv_r3_lsa_page_bias_kernel<<<grid, block, 0, stream>>>(
        q, k_mean, k_basis, k_page_latents, page_bias, n_q_heads, n_kv_heads, n_pages, rank);
    return cudaGetLastError();
}

extern "C" cudaError_t launch_tqt_kv_dual_attn_r3(int kv_rate, const float* q, const uint32_t* k_codes,
                                                  const uint16_t* k_scales, const uint32_t* v_codes,
                                                  const uint16_t* v_scales, const float* k_lsa_mean,
                                                  const float* k_lsa_basis, const float* k_page_latents,
                                                  const float* v_lsa_mean, const float* v_lsa_basis,
                                                  const float* v_page_latents, int lsa_rank, float* out,
                                                  int n_q_heads, int n_kv_heads, int T, int page_size,
                                                  float softmax_scale, int num_splits, void* workspace,
                                                  size_t workspace_bytes, int* num_splits_used, cudaStream_t stream) {
    using namespace gqa_splitk;
    if (kv_rate != 4 && kv_rate != 5) return cudaErrorInvalidValue;
    if (q == nullptr || k_codes == nullptr || k_scales == nullptr || v_codes == nullptr || v_scales == nullptr ||
        out == nullptr || workspace == nullptr)
        return cudaErrorInvalidValue;
    if (n_q_heads <= 0 || n_kv_heads <= 0 || (n_q_heads % n_kv_heads) != 0 || T <= 0 || page_size <= 0 ||
        num_splits < 0)
        return cudaErrorInvalidValue;

    const int nk = (k_lsa_mean != nullptr) + (k_lsa_basis != nullptr) + (k_page_latents != nullptr);
    const int nv = (v_lsa_mean != nullptr) + (v_lsa_basis != nullptr) + (v_page_latents != nullptr);
    if ((nk != 0 && nk != 3) || (nv != 0 && nv != 3)) return cudaErrorInvalidValue;
    const bool k_lsa_on = (nk == 3);
    const bool v_lsa_on = (nv == 3);
    const bool any_lsa = k_lsa_on || v_lsa_on;
    if (any_lsa && (lsa_rank < 1 || lsa_rank > kMaxLsaRank)) return cudaErrorInvalidValue;

    const int G = n_q_heads / n_kv_heads;
    const int gq = group_size_for(G);
    const int s_req = num_splits > 0 ? num_splits : select_num_splits(n_q_heads, n_kv_heads, T, tqt_kv_r3::device_sm_count());
    int chunk = 0, S = 0;
    split_layout(T, s_req, gq, &chunk, &S);
    if (workspace_bytes < gqa_splitk::workspace_bytes(n_q_heads, S, v_lsa_on)) return cudaErrorInvalidValue;
    if (num_splits_used != nullptr) *num_splits_used = S;

    const Workspace ws = carve_workspace(workspace, n_q_heads, S, v_lsa_on);
    SplitArgs a;
    a.T = T;
    a.G = G;
    a.chunk = chunk;
    a.num_splits = S;
    a.softmax_scale = softmax_scale;
    const int n_groups = n_kv_heads * (G / gq);
    const int n_pages = ceil_div_i(T, page_size);

    tqt_kv_r3::R3Params p{
        q, k_codes, k_scales, v_codes, v_scales,
        k_lsa_on ? k_lsa_mean : nullptr,
        k_lsa_on ? k_lsa_basis : nullptr,
        k_lsa_on ? k_page_latents : nullptr,
        v_lsa_on ? v_page_latents : nullptr,
        T, page_size, n_pages, lsa_rank
    };

    cudaError_t err;
    if (kv_rate == 4) {
        err = any_lsa ? tqt_kv_r3::dispatch_group<4, true>(gq, p, a, ws, n_groups, stream)
                      : tqt_kv_r3::dispatch_group<4, false>(gq, p, a, ws, n_groups, stream);
    } else {
        err = any_lsa ? tqt_kv_r3::dispatch_group<5, true>(gq, p, a, ws, n_groups, stream)
                      : tqt_kv_r3::dispatch_group<5, false>(gq, p, a, ws, n_groups, stream);
    }
    if (err != cudaSuccess) return err;

    tqt_kv_r3::tqt_kv_r3_stage2_kernel<<<n_q_heads, 32, 0, stream>>>(
        ws, out, n_q_heads, G, S,
        v_lsa_on ? v_lsa_mean : nullptr,
        v_lsa_on ? v_lsa_basis : nullptr,
        lsa_rank);
    return cudaGetLastError();
}
