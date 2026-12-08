// SPDX-License-Identifier: Apache-2.0
// Provenance: extracted from the TQT-KV kernels written for a fork of the Strata engine (MIT License,
// Copyright (c) 2026 Niko1221 and the Strata contributors; see NOTICE and LICENSE-NOTICE.md).  The open-block
// sealing scheme follows SealKV (Yang et al., arXiv:2612.02036); the FP16 sink follows StreamingLLM (Xiao et al.).
// csrc/kv_tqt_seal_r2.cu - Zero-LUT TQT-KV (KV=4/KV=5) R128 rotation, 64-token FP16 open-page staging
// (64x amortized GPU tail-biting Viterbi encoder), paged append/gather, and exact TQT-CLAMP-1 (<= 0x7BFF) decode.
#include "kv_tqt.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace tqt {
namespace {

constexpr uint32_t kFullMask = 0xFFFFFFFFu;
__device__ constexpr uint32_t kS1Dev[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "kv_tqt: %s: %s\n", what, cudaGetErrorString(e));
        std::abort();
    }
}

__device__ __forceinline__ uint32_t s1_word_dev(int q) {
    return q == 0 ? kS1Dev[0] : (q == 1 ? kS1Dev[1] : (q == 2 ? kS1Dev[2] : kS1Dev[3]));
}

__device__ __forceinline__ void warp_fwht128_in_place_dev(float (&v)[4], int lane) {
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

// Forward R128: H_128 D_S1 x / sqrt(128) on each 128-dim block (2 blocks per 256-dim row).
// Inverse R128: D_S1 H_128 y / sqrt(128) on each 128-dim block.
template <bool INVERSE>
__global__ void tqt_rot128_kernel(const float* __restrict__ src, float* __restrict__ dst, int64_t n_blocks_128) {
    const int64_t blk = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (blk >= n_blocks_128) return;
    const int lane = threadIdx.x;
    const uint32_t sw = s1_word_dev(lane >> 3);
    const uint32_t sb = (uint32_t) (4 * lane) & 31u;

    const float4 in = *reinterpret_cast<const float4*>(src + blk * 128 + 4 * lane);
    float v[4] = {in.x, in.y, in.z, in.w};
    if constexpr (!INVERSE) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float sgn = ((sw >> (sb + (uint32_t) j)) & 1u) ? -1.0f : 1.0f;
            v[j] = __fmul_rn(v[j], sgn);
        }
    }
    warp_fwht128_in_place_dev(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        v[j] = __fmul_rn(v[j], kTqtInvSqrt128);
        if constexpr (INVERSE) {
            const float sgn = ((sw >> (sb + (uint32_t) j)) & 1u) ? -1.0f : 1.0f;
            v[j] = __fmul_rn(v[j], sgn);
        }
    }
    *reinterpret_cast<float4*>(dst + blk * 128 + 4 * lane) = make_float4(v[0], v[1], v[2], v[3]);
}

// Fused forward R128 on K and V buffers in-place (grid.y = 2: 0=K, 1=V).
__global__ void tqt_rot128_fwd_pair_kernel(float* __restrict__ k_buf, float* __restrict__ v_buf, int64_t n_blocks_each) {
    const int64_t blk = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (blk >= n_blocks_each) return;
    float* buf = (blockIdx.y == 0) ? k_buf : v_buf;
    const int lane = threadIdx.x;
    const uint32_t sw = s1_word_dev(lane >> 3);
    const uint32_t sb = (uint32_t) (4 * lane) & 31u;

    const float4 in = *reinterpret_cast<const float4*>(buf + blk * 128 + 4 * lane);
    float v[4] = {in.x, in.y, in.z, in.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float sgn = ((sw >> (sb + (uint32_t) j)) & 1u) ? -1.0f : 1.0f;
        v[j] = __fmul_rn(v[j], sgn);
    }
    warp_fwht128_in_place_dev(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], kTqtInvSqrt128);
    *reinterpret_cast<float4*>(buf + blk * 128 + 4 * lane) = make_float4(v[0], v[1], v[2], v[3]);
}

// Encoder-only GPU half2 codebook table (64 KiB for KV=4, 128 KiB for KV=5), built on GPU using the exact
// zero-LUT hash formula. The decode attention kernel NEVER touches these tables (100% Zero-LUT decode).
template <int KV>
__global__ void build_enc_table_kernel(__half2* __restrict__ tbl) {
    constexpr int L = 10 + KV;
    constexpr uint32_t N = 1u << L;
    constexpr uint32_t HMUL = 0x9E3779B1u << (32 - L);
    constexpr uint32_t HADD = 0x7F4A7C15u << (32 - L);
    const uint32_t w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= N) return;
    const uint32_t x = w * HMUL + HADD;
    const uint32_t y = tqt_rotl16(x);
    const uint32_t z = y * 0x2C1B3C6Du + 0x9E3779B9u;
    const uint32_t u = z * 0x297A2D39u + 0x7F4A7C15u;
    const uint32_t h = tqt_hadd2_rn((z & 0x8FFF8FFFu) ^ 0x3B603B60u, (u & 0x8FFF8FFFu) ^ 0x3B603B60u);
    tbl[w] = *reinterpret_cast<const __half2*>(&h);
}

__half2* g_enc_tbl_kv4 = nullptr;
__half2* g_enc_tbl_kv5 = nullptr;
std::once_flag g_enc_init_once;

__device__ __forceinline__ uint16_t clamp_f16_bits_tqt_dev(float x) {
    if (!isfinite(x) || x <= 0.0f) return 0x3C00u;  // 1.0f fallback matching tqt_kv_core.py
    if (x >= 65504.0f) return kTqtClampMaxF16;
    const uint16_t h = __half_as_ushort(__float2half_rn(x));
    if ((h & 0x7FFFu) > kTqtClampMaxF16) return kTqtClampMaxF16;
    if ((h & 0x7FFFu) == 0u) return 0x0001u;
    return h;
}

template <int KV>
__device__ __forceinline__ int cost_idx(int s) {
    if constexpr (KV == 5) return s + (s >> 5);   // 1024 + 32 = 1056 floats
    else return s + (s >> 4);                     // 1024 + 64 = 1088 floats
}

// Core CTA-cooperative 2-pass tail-biting Viterbi encoder for ONE 128-dim rotated block.
// SRC_F16=false reads FP32 `x128_f32`; SRC_F16=true reads FP16 `x128_f16` (from open-page stage).
// Ends with __syncthreads() so callers can safely loop over multiple blocks reusing `smem_raw`.
template <int KV, bool SRC_F16>
__device__ void encode_block_128_cta(const float* __restrict__ x128_f32,
                                     const uint16_t* __restrict__ x128_f16,
                                     const uint16_t* __restrict__ mu128_f16,
                                     const __half2* __restrict__ enc_tbl,
                                     uint32_t* __restrict__ out_codes,
                                     uint16_t* __restrict__ out_scale,
                                     uint8_t* smem_raw) {
    static_assert(KV == 4 || KV == 5);
    constexpr int NU = 1 << KV;
    constexpr int WPB = 2 * KV;
    constexpr int COST_LEN = (KV == 5) ? 1056 : 1088;
    constexpr int PASS1_STEPS = 16;

    float* s_cost_a = reinterpret_cast<float*>(smem_raw);
    float* s_cost_b = s_cost_a + COST_LEN;
    float* s_t      = s_cost_b + COST_LEN;     // 128 normalized targets
    uint8_t* s_bp   = reinterpret_cast<uint8_t*>(s_t + 128);  // KV=4: [64][512] nibble-packed (32 KiB -> 41 KiB total < 48 KiB!); KV=5: [64][1024] (64 KiB)

    const int tid = threadIdx.x;  // 0..255

    __shared__ float s_sum_sq[8];
    __shared__ uint16_t s_scale_bits;
    __shared__ float s_inv_scale;

    float v_sq = 0.0f;
    float x_val = 0.0f;
    if (tid < 128) {
        if constexpr (SRC_F16) {
            x_val = __half2float(__ushort_as_half(__ldg(x128_f16 + tid)));
        } else {
            x_val = x128_f32[tid];
        }
        if (mu128_f16 != nullptr) {
            x_val -= __half2float(__ushort_as_half(__ldg(mu128_f16 + tid)));
        }
        if (!isfinite(x_val)) x_val = 0.0f;
        v_sq = x_val * x_val;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v_sq += __shfl_xor_sync(kFullMask, v_sq, o);
    if ((tid & 31) == 0) s_sum_sq[tid >> 5] = v_sq;
    __syncthreads();
    if (tid == 0) {
        const float tot = s_sum_sq[0] + s_sum_sq[1] + s_sum_sq[2] + s_sum_sq[3];
        const float code_rms = (KV == 5) ? kTqtCodeRms5 : kTqtCodeRms4;
        const float raw_scale = sqrtf(tot * (1.0f / 128.0f)) / code_rms;
        const uint16_t sh = clamp_f16_bits_tqt_dev(raw_scale);
        s_scale_bits = sh;
        const float sf = __half2float(__ushort_as_half(sh));
        s_inv_scale = (sf > 0.0f) ? (1.0f / sf) : 1.0f;
    }
    __syncthreads();
    if (tid < 128) {
        s_t[tid] = x_val * s_inv_scale;
    }

    constexpr int STRIDE = (KV == 5) ? 32 : 64;
    const int g  = tid & (STRIDE - 1);
    const int k0 = (tid / STRIDE) * 4;
    const int ns0 = g + STRIDE * (k0 + 0);
    const int ns1 = g + STRIDE * (k0 + 1);
    const int ns2 = g + STRIDE * (k0 + 2);
    const int ns3 = g + STRIDE * (k0 + 3);
    const int cidx0 = cost_idx<KV>(ns0);
    const int cidx1 = cost_idx<KV>(ns1);
    const int cidx2 = cost_idx<KV>(ns2);
    const int cidx3 = cost_idx<KV>(ns3);
    const int prev_base = g << KV;

    const __half2* tbl0 = enc_tbl + (ns0 << KV);
    const __half2* tbl1 = enc_tbl + (ns1 << KV);
    const __half2* tbl2 = enc_tbl + (ns2 << KV);
    const __half2* tbl3 = enc_tbl + (ns3 << KV);

    s_cost_a[cidx0] = 0.0f;
    s_cost_a[cidx1] = 0.0f;
    s_cost_a[cidx2] = 0.0f;
    s_cost_a[cidx3] = 0.0f;
    __syncthreads();

    float* cur_in  = s_cost_a;
    float* cur_out = s_cost_b;

    for (int step_i = 0; step_i < PASS1_STEPS; ++step_i) {
        const int p = (kTqtNumSteps - PASS1_STEPS) + step_i;
        const float t0 = s_t[2 * p];
        const float t1 = s_t[2 * p + 1];

        float b0 = 1e30f, b1 = 1e30f, b2 = 1e30f, b3 = 1e30f;
        const float* pbase = cur_in + cost_idx<KV>(prev_base);
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const float pc = pbase[u];
            const float2 f0 = __half22float2(__ldg(tbl0 + u));
            const float2 f1 = __half22float2(__ldg(tbl1 + u));
            const float2 f2 = __half22float2(__ldg(tbl2 + u));
            const float2 f3 = __half22float2(__ldg(tbl3 + u));

            const float d0x = f0.x - t0, d0y = f0.y - t1;
            const float d1x = f1.x - t0, d1y = f1.y - t1;
            const float d2x = f2.x - t0, d2y = f2.y - t1;
            const float d3x = f3.x - t0, d3y = f3.y - t1;

            b0 = fminf(b0, pc + d0x * d0x + d0y * d0y);
            b1 = fminf(b1, pc + d1x * d1x + d1y * d1y);
            b2 = fminf(b2, pc + d2x * d2x + d2y * d2y);
            b3 = fminf(b3, pc + d3x * d3x + d3y * d3y);
        }
        cur_out[cidx0] = b0;
        cur_out[cidx1] = b1;
        cur_out[cidx2] = b2;
        cur_out[cidx3] = b3;
        __syncthreads();
        float* tmp = cur_in; cur_in = cur_out; cur_out = tmp;
    }

    __shared__ float s_min_val[8];
    __shared__ int   s_min_idx[8];
    __shared__ int   s_start_state;

    float best_v = cur_in[cidx0]; int best_s = ns0;
    float v1 = cur_in[cidx1]; if (v1 < best_v) { best_v = v1; best_s = ns1; }
    float v2 = cur_in[cidx2]; if (v2 < best_v) { best_v = v2; best_s = ns2; }
    float v3 = cur_in[cidx3]; if (v3 < best_v) { best_v = v3; best_s = ns3; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(kFullMask, best_v, o);
        const int   os = __shfl_xor_sync(kFullMask, best_s, o);
        if (ov < best_v || (ov == best_v && os < best_s)) { best_v = ov; best_s = os; }
    }
    if ((tid & 31) == 0) {
        s_min_val[tid >> 5] = best_v;
        s_min_idx[tid >> 5] = best_s;
    }
    __syncthreads();
    if (tid == 0) {
        float gv = s_min_val[0]; int gs = s_min_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_min_val[w] < gv || (s_min_val[w] == gv && s_min_idx[w] < gs)) {
                gv = s_min_val[w]; gs = s_min_idx[w];
            }
        }
        s_start_state = gs;
    }
    __syncthreads();

    const int ss = s_start_state;
    cur_in  = s_cost_a;
    cur_out = s_cost_b;
    cur_in[cidx0] = (ns0 == ss) ? 0.0f : 1e30f;
    cur_in[cidx1] = (ns1 == ss) ? 0.0f : 1e30f;
    cur_in[cidx2] = (ns2 == ss) ? 0.0f : 1e30f;
    cur_in[cidx3] = (ns3 == ss) ? 0.0f : 1e30f;
    __syncthreads();

    for (int p = 0; p < kTqtNumSteps; ++p) {
        const float t0 = s_t[2 * p];
        const float t1 = s_t[2 * p + 1];

        float b0 = 1e30f, b1 = 1e30f, b2 = 1e30f, b3 = 1e30f;
        uint8_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        const float* pbase = cur_in + cost_idx<KV>(prev_base);
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const float pc = pbase[u];
            const float2 f0 = __half22float2(__ldg(tbl0 + u));
            const float2 f1 = __half22float2(__ldg(tbl1 + u));
            const float2 f2 = __half22float2(__ldg(tbl2 + u));
            const float2 f3 = __half22float2(__ldg(tbl3 + u));

            const float d0x = f0.x - t0, d0y = f0.y - t1;
            const float d1x = f1.x - t0, d1y = f1.y - t1;
            const float d2x = f2.x - t0, d2y = f2.y - t1;
            const float d3x = f3.x - t0, d3y = f3.y - t1;

            const float c0 = pc + d0x * d0x + d0y * d0y;
            const float c1 = pc + d1x * d1x + d1y * d1y;
            const float c2 = pc + d2x * d2x + d2y * d2y;
            const float c3 = pc + d3x * d3x + d3y * d3y;

            if (c0 < b0) { b0 = c0; a0 = (uint8_t) u; }
            if (c1 < b1) { b1 = c1; a1 = (uint8_t) u; }
            if (c2 < b2) { b2 = c2; a2 = (uint8_t) u; }
            if (c3 < b3) { b3 = c3; a3 = (uint8_t) u; }
        }
        cur_out[cidx0] = b0;
        cur_out[cidx1] = b1;
        cur_out[cidx2] = b2;
        cur_out[cidx3] = b3;
        if constexpr (KV == 4) {
            // Nibble-pack (ns0, ns1) and (ns2, ns3) into 2 exclusive bytes per thread -> 32 KiB s_bp (41 KiB total < 48 KiB!)
            uint8_t* bp_row = s_bp + p * 512;
            const int pair0 = (k0 >> 1) * 64 + g;
            bp_row[pair0]      = (uint8_t) ((a0 & 0x0Fu) | (uint8_t) (a1 << 4));
            bp_row[pair0 + 64] = (uint8_t) ((a2 & 0x0Fu) | (uint8_t) (a3 << 4));
        } else {
            uint8_t* bp_row = s_bp + p * kTqtNumStates;
            bp_row[ns0] = a0;
            bp_row[ns1] = a1;
            bp_row[ns2] = a2;
            bp_row[ns3] = a3;
        }
        __syncthreads();
        float* tmp = cur_in; cur_in = cur_out; cur_out = tmp;
    }

    if (tid == 0) {
        uint32_t packed[WPB];
#pragma unroll
        for (int w = 0; w < WPB; ++w) packed[w] = 0u;

        int s_cur = ss;
        for (int p = kTqtNumSteps - 1; p >= 0; --p) {
            uint32_t u_p;
            if constexpr (KV == 4) {
                const int gg = s_cur & 63;
                const int kk = s_cur >> 6;
                const uint8_t b = s_bp[p * 512 + (kk >> 1) * 64 + gg];
                u_p = (kk & 1) ? (uint32_t) (b >> 4) : (uint32_t) (b & 0x0Fu);
            } else {
                u_p = (uint32_t) s_bp[p * kTqtNumStates + s_cur];
            }
            const int bit0 = p * KV;
            const int w = bit0 >> 5;
            const int sh = bit0 & 31;
            packed[w] |= (u_p << sh);
            if (sh + KV > 32) packed[w + 1] |= (u_p >> (32 - sh));
            s_cur = ((s_cur << KV) | (int) u_p) & (kTqtNumStates - 1);
        }
#pragma unroll
        for (int w = 0; w < WPB; ++w) out_codes[w] = packed[w];
        *out_scale = s_scale_bits;
    }
    __syncthreads();
}

// ---- Direct batch encode kernel (FP32 -> TQT packed) for interior full 64-token blocks ----
template <int KV>
__global__ void kv_append_tqt_batch_kernel(uint8_t* __restrict__ k_tqt, uint8_t* __restrict__ v_tqt,
                                           const uint16_t* __restrict__ k_mu, const uint16_t* __restrict__ v_mu,
                                           const int32_t* __restrict__ page_table, int64_t pos0,
                                           const float* __restrict__ K, const float* __restrict__ V,
                                           int n_head_kv, int page_size,
                                           const __half2* __restrict__ enc_tbl) {
    extern __shared__ uint8_t smem_raw[];
    constexpr int WPB = 2 * KV;
    constexpr int BPH = 16 * KV + 4;

    const int lane_id = blockIdx.x;
    const int blk128  = lane_id & 1;
    const int hkv     = (lane_id >> 1) % n_head_kv;
    const int is_v    = lane_id / (2 * n_head_kv);
    const int64_t t   = (int64_t) blockIdx.y;

    const int64_t pos  = pos0 + t;
    const int64_t page = page_table[pos / page_size];
    if (page < 0) return;
    const int64_t off  = pos % page_size;
    const int64_t row  = (page * n_head_kv + hkv) * page_size + off;

    const float* src = (is_v ? V : K) + ((t * n_head_kv + hkv) * 256 + blk128 * 128);
    const uint16_t* mu_tbl = is_v ? v_mu : k_mu;
    const uint16_t* mu128 = mu_tbl ? (mu_tbl + ((((pos >> 6) * n_head_kv + hkv) * 256) + blk128 * 128)) : nullptr;
    uint8_t* dst_head = (is_v ? v_tqt : k_tqt) + row * BPH;
    uint32_t* out_codes = reinterpret_cast<uint32_t*>(dst_head) + blk128 * WPB;
    uint16_t* out_scale = reinterpret_cast<uint16_t*>(dst_head + 16 * KV) + blk128;

    encode_block_128_cta<KV, false>(src, nullptr, mu128, enc_tbl, out_codes, out_scale, smem_raw);
}

// ---- Direct steps encode kernel (fallback when stage_k/stage_v are null) ----
template <int KV>
__global__ void kv_append_tqt_steps_direct_kernel(uint8_t* __restrict__ k_tqt, uint8_t* __restrict__ v_tqt,
                                                  const int32_t* __restrict__ page_table,
                                                  const int32_t* __restrict__ step, int step_stride,
                                                  const float* __restrict__ kcur, const float* __restrict__ vcur,
                                                  int n_head_kv, int page_size,
                                                  const __half2* __restrict__ enc_tbl) {
    extern __shared__ uint8_t smem_raw[];
    constexpr int WPB = 2 * KV;
    constexpr int BPH = 16 * KV + 4;

    const int lane_id = blockIdx.x;
    const int blk128  = lane_id & 1;
    const int hkv     = (lane_id >> 1) % n_head_kv;
    const int is_v    = lane_id / (2 * n_head_kv);
    const int64_t t   = (int64_t) blockIdx.y;

    const int64_t pos = (int64_t) step[t * step_stride + kStepPos];
    if (pos < 0) return;
    const int64_t page = page_table[pos / page_size];
    if (page < 0) return;
    const int64_t off  = pos % page_size;
    const int64_t row  = (page * n_head_kv + hkv) * page_size + off;

    const float* src = (is_v ? vcur : kcur) + ((t * n_head_kv + hkv) * 256 + blk128 * 128);
    uint8_t* dst_head = (is_v ? v_tqt : k_tqt) + row * BPH;
    uint32_t* out_codes = reinterpret_cast<uint32_t*>(dst_head) + blk128 * WPB;
    uint16_t* out_scale = reinterpret_cast<uint16_t*>(dst_head + 16 * KV) + blk128;

    encode_block_128_cta<KV, false>(src, nullptr, nullptr, enc_tbl, out_codes, out_scale, smem_raw);
}

// ---- Per-64-token rotated-domain FP16 mean (k_mu / v_mu) kernels (TQT-KV open-block centering) ----
// Decode/verify conditional mean kernel: grid = (n_head_kv, 2), block = 256, 0 SMEM (< 1 us fast exit on 63/64 tokens).
__global__ void kv_tqt_mu_steps_kernel(uint16_t* __restrict__ k_mu, uint16_t* __restrict__ v_mu,
                                       const uint16_t* __restrict__ stage_k, const uint16_t* __restrict__ stage_v,
                                       const int32_t* __restrict__ step, int step_stride, int n_steps, int n_head_kv) {
    const int hkv   = (int) blockIdx.x;
    const bool is_v = blockIdx.y != 0u;
    const int d     = (int) threadIdx.x;
    uint16_t* mu_tbl = is_v ? v_mu : k_mu;
    const uint16_t* stg = is_v ? stage_v : stage_k;
    if (!mu_tbl || !stg) return;

    for (int i = 0; i < n_steps; ++i) {
        const int32_t pos = __ldg(step + (long long) i * step_stride + kStepPos);
        if (pos < 0 || (pos & (kTqtStageBlock - 1)) != (kTqtStageBlock - 1)) continue;
        const int64_t blk  = (int64_t) pos >> 6;
        const int64_t buf0 = (blk & 1ll) << 6;
        float acc = 0.0f;
        for (int m = 0; m < kTqtStageBlock; ++m) {
            acc += __half2float(__ushort_as_half(__ldg(stg + (((buf0 + m) * n_head_kv + hkv) * 256 + d))));
        }
        mu_tbl[(blk * n_head_kv + hkv) * 256 + d] = __half_as_ushort(__float2half_rn(acc * (1.0f / (float) kTqtStageBlock)));
    }
}

// Prefill single-block mean from FP16 stage: grid = (n_head_kv, 2), block = 256.
__global__ void kv_tqt_mu_one_block_kernel(uint16_t* __restrict__ k_mu, uint16_t* __restrict__ v_mu,
                                           const uint16_t* __restrict__ stage_k, const uint16_t* __restrict__ stage_v,
                                           int64_t blk, int n_head_kv) {
    const int hkv   = (int) blockIdx.x;
    const bool is_v = blockIdx.y != 0u;
    const int d     = (int) threadIdx.x;
    uint16_t* mu_tbl = is_v ? v_mu : k_mu;
    const uint16_t* stg = is_v ? stage_v : stage_k;
    if (!mu_tbl || !stg) return;
    const int64_t buf0 = (blk & 1ll) << 6;
    float acc = 0.0f;
    for (int m = 0; m < kTqtStageBlock; ++m) {
        acc += __half2float(__ushort_as_half(__ldg(stg + (((buf0 + m) * n_head_kv + hkv) * 256 + d))));
    }
    mu_tbl[(blk * n_head_kv + hkv) * 256 + d] = __half_as_ushort(__float2half_rn(acc * (1.0f / (float) kTqtStageBlock)));
}

// Prefill interior full blocks mean from FP32 K/V: grid = (n_head_kv, n_full_blocks, 2), block = 256.
__global__ void kv_tqt_mu_batch_kernel(uint16_t* __restrict__ k_mu, uint16_t* __restrict__ v_mu,
                                       const float* __restrict__ K, const float* __restrict__ V,
                                       int64_t blk0, int n_head_kv) {
    const int hkv     = (int) blockIdx.x;
    const int64_t bi  = (int64_t) blockIdx.y;
    const bool is_v   = blockIdx.z != 0u;
    const int d       = (int) threadIdx.x;
    uint16_t* mu_tbl  = is_v ? v_mu : k_mu;
    if (!mu_tbl) return;
    const float* src  = is_v ? V : K;
    const int64_t t0  = bi << 6;
    float acc = 0.0f;
    for (int m = 0; m < kTqtStageBlock; ++m) {
        acc += src[((t0 + m) * n_head_kv + hkv) * 256 + d];
    }
    mu_tbl[((blk0 + bi) * n_head_kv + hkv) * 256 + d] =
        __half_as_ushort(__float2half_rn(acc * (1.0f / (float) kTqtStageBlock)));
}

// ---- 64-Token FP16 Open-Page Staging Kernels (64x Viterbi amortization!) ----

// Fast FP16 stage write for decode/verify steps (CUDA-graph-capturable, < 2 us).
// Grid: (n_head_kv, n_steps, 2), Block: 256 threads. Also updates `*sealed_end = (max_valid_pos + 1) & ~63`.
__global__ void kv_stage_tqt_steps_kernel(uint16_t* __restrict__ stage_k, uint16_t* __restrict__ stage_v,
                                          int32_t* __restrict__ sealed_end,
                                          const int32_t* __restrict__ step, int step_stride, int n_steps,
                                          const float* __restrict__ kcur, const float* __restrict__ vcur,
                                          int n_head_kv) {
    const int hkv      = (int) blockIdx.x;
    const int step_idx = (int) blockIdx.y;
    const bool is_v    = blockIdx.z != 0u;
    const int d        = (int) threadIdx.x;  // 0..255

    if (hkv == 0 && step_idx == 0 && !is_v && d == 0 && sealed_end != nullptr) {
        int32_t max_pos = -1;
        for (int i = 0; i < n_steps; ++i) {
            const int32_t p = __ldg(step + (long long) i * step_stride + kStepPos);
            if (p > max_pos) max_pos = p;
        }
        if (max_pos >= 0) {
            *sealed_end = (max_pos + 1) & ~(kTqtStageBlock - 1);
        }
    }

    const int64_t pos = (int64_t) __ldg(step + (long long) step_idx * step_stride + kStepPos);
    if (pos < 0) return;
    if (hkv == 0 && !is_v && d == 0 && sealed_end != nullptr)   // rev 2.1: this half now holds block pos / 64
        sealed_end[kTqtCtlTag0 + (int) ((pos >> 6) & 1)] = (int32_t) (pos >> 6);

    const float x = (is_v ? vcur : kcur)[((int64_t) step_idx * n_head_kv + hkv) * 256 + d];
    const uint16_t h16 = __half_as_ushort(__float2half_rn(x));
    uint16_t* stg = is_v ? stage_v : stage_k;
    const int64_t srow = (pos & (kTqtStageRows - 1)) * n_head_kv + hkv;
    stg[srow * 256 + d] = h16;
    if (pos < kTqtSinkRows) {
        const int64_t sink_row = (kTqtStageRows + pos) * n_head_kv + hkv;
        stg[sink_row * 256 + d] = h16;
    }
}

// Conditional 1-wave 64-CTA seal kernel for decode/verify steps (CUDA-graph-capturable!).
// Grid: (4 * n_head_kv, 8, 1) = 64 CTAs on Qwen4 (<= 82 SMs = 1 wave).
// On 63/64 tokens, exits on instruction 3 (< 1.5 us). On the 64th token ((pos & 63) == 63), all 64 CTAs
// seal the completed 64-token block from FP16 stage into TQT packed pool in parallel (8 tokens/CTA).
template <int KV>
__global__ void kv_seal_tqt_steps_kernel(uint8_t* __restrict__ k_tqt, uint8_t* __restrict__ v_tqt,
                                         const uint16_t* __restrict__ k_mu, const uint16_t* __restrict__ v_mu,
                                         const uint16_t* __restrict__ stage_k, const uint16_t* __restrict__ stage_v,
                                         const int32_t* __restrict__ page_table,
                                         const int32_t* __restrict__ step, int step_stride, int n_steps,
                                         int n_head_kv, int page_size,
                                         const __half2* __restrict__ enc_tbl) {
    bool any_seal = false;
    for (int i = 0; i < n_steps; ++i) {
        const int32_t pos = __ldg(step + (long long) i * step_stride + kStepPos);
        if (pos >= 0 && (pos & (kTqtStageBlock - 1)) == (kTqtStageBlock - 1)) {
            any_seal = true;
            break;
        }
    }
    if (!any_seal) return;

    extern __shared__ uint8_t smem_raw[];
    constexpr int WPB = 2 * KV;
    constexpr int BPH = 16 * KV + 4;

    const int lane_id = (int) blockIdx.x;
    const int blk128  = lane_id & 1;
    const int hkv     = (lane_id >> 1) % n_head_kv;
    const int is_v    = lane_id / (2 * n_head_kv);
    const int m0      = (int) blockIdx.y;
    const int m_step  = (int) gridDim.y;

    const uint16_t* stg    = is_v ? stage_v : stage_k;
    const uint16_t* mu_tbl = is_v ? v_mu : k_mu;
    uint8_t* dst_pool      = is_v ? v_tqt : k_tqt;

    for (int i = 0; i < n_steps; ++i) {
        const int32_t pos = __ldg(step + (long long) i * step_stride + kStepPos);
        if (pos < 0 || (pos & (kTqtStageBlock - 1)) != (kTqtStageBlock - 1)) continue;
        const int64_t blk  = (int64_t) pos >> 6;
        const int64_t p0   = blk << 6;
        const int64_t buf0 = (blk & 1ll) << 6;
        const uint16_t* mu128 = mu_tbl ? (mu_tbl + ((blk * n_head_kv + hkv) * 256 + blk128 * 128)) : nullptr;
        for (int m = m0; m < kTqtStageBlock; m += m_step) {
            const int64_t cp   = p0 + m;
            const int64_t page = (int64_t) page_table[cp / page_size];
            if (page < 0) continue;
            const int64_t off  = cp % page_size;
            const int64_t row  = (page * n_head_kv + hkv) * page_size + off;
            const uint16_t* src_f16 = stg + (((buf0 + m) * n_head_kv + hkv) * 256 + blk128 * 128);
            uint8_t* dst_head   = dst_pool + row * BPH;
            uint32_t* out_codes = reinterpret_cast<uint32_t*>(dst_head) + blk128 * WPB;
            uint16_t* out_scale = reinterpret_cast<uint16_t*>(dst_head + 16 * KV) + blk128;
            encode_block_128_cta<KV, true>(nullptr, src_f16, mu128, enc_tbl, out_codes, out_scale, smem_raw);
        }
    }
}

// Hydrate [b0*64 .. pos0-1] into the FP16 stage when the stage half of block b0 does not hold b0's rows (rev 2.1: the
// half's block tag, sealed_end[kTqtCtlTag0 + (b0 & 1)]).  Block 0: an exact copy from the FP16 sink rows; later blocks:
// decoded from the sealed TQT pool (+ mu) - such a block was completed (and sealed) before the half moved on.
// (Revision 2 decided by `(b0 << 6) < *sealed_end`: a rejected draft can seal the open block, and its exact rows were then
// replaced by lossy ones.)  Grid: (n_head_kv, pos0 & 63), Block: 32 threads (1 warp = 32 lanes x 8 dims = 256 dims).
template <int KV>
__device__ __forceinline__ void tqt_hydrate_row(const uint8_t* __restrict__ k_tqt, const uint8_t* __restrict__ v_tqt,
                                                const uint16_t* __restrict__ k_mu, const uint16_t* __restrict__ v_mu,
                                                uint16_t* __restrict__ stage_k, uint16_t* __restrict__ stage_v,
                                                const int32_t* __restrict__ page_table,
                                                int64_t b0, int64_t m, int hkv, int lane, int n_head_kv, int page_size) {
    const int d0 = lane * 8;
    const int64_t b0_start = b0 << 6;
    const int64_t srow = (((b0 & 1ll) << 6) + m) * n_head_kv + hkv;
    uint16_t* dk = stage_k + srow * 256 + d0;
    uint16_t* dv = stage_v + srow * 256 + d0;
    if (b0 == 0) {   // the lossless sink holds cells [0, 64)
        const int64_t sink = ((int64_t) kTqtStageRows + m) * n_head_kv + hkv;
        *reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(stage_k + sink * 256 + d0);
        *reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(stage_v + sink * 256 + d0);
        return;
    }
    constexpr int BPH = 16 * KV + 4;
    const int64_t cp   = b0_start + m;
    const int64_t page = (int64_t) page_table[cp / page_size];
    if (page < 0) return;
    const int64_t off  = cp % page_size;
    const int64_t row  = (page * n_head_kv + hkv) * page_size + off;
    float fk[8], fv[8];
    load8_tqt_core<KV>(k_tqt + row * BPH, d0, fk);
    load8_tqt_core<KV>(v_tqt + row * BPH, d0, fv);
    const int64_t mu_off = (b0 * n_head_kv + hkv) * 256 + d0;
    if (k_mu != nullptr) {
        for (int j = 0; j < 8; ++j) fk[j] += __half2float(__ushort_as_half(__ldg(k_mu + mu_off + j)));
    }
    if (v_mu != nullptr) {
        for (int j = 0; j < 8; ++j) fv[j] += __half2float(__ushort_as_half(__ldg(v_mu + mu_off + j)));
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        dk[j] = __half_as_ushort(__float2half_rn(fk[j]));
        dv[j] = __half_as_ushort(__float2half_rn(fv[j]));
    }
}

template <int KV>
__global__ void kv_tqt_hydrate_prefix_kernel(const uint8_t* __restrict__ k_tqt, const uint8_t* __restrict__ v_tqt,
                                             const uint16_t* __restrict__ k_mu, const uint16_t* __restrict__ v_mu,
                                             uint16_t* __restrict__ stage_k, uint16_t* __restrict__ stage_v,
                                             const int32_t* __restrict__ sealed_end,
                                             const int32_t* __restrict__ page_table,
                                             int64_t b0, int n_head_kv, int page_size) {
    if (sealed_end == nullptr) return;
    if (__ldg(sealed_end + kTqtCtlTag0 + (int) (b0 & 1ll)) == (int32_t) b0) return;   // the half holds b0: exact rows
    tqt_hydrate_row<KV>(k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, page_table, b0, (int64_t) blockIdx.y,
                        (int) blockIdx.x, (int) threadIdx.x, n_head_kv, page_size);
}

// rev 2.1: the verify-window / decode path's hydrate (revision 2 had none there).  pos0 = the smallest position of the steps (read
// on the device: CUDA-graph-capturable); rows [pos0 & ~63, pos0) of its block as kv_tqt_hydrate_prefix_kernel.  Exits at
// once when pos0 starts a block or the half holds the block (every ordinary decode step).  Grid: (n_head_kv, 63), Block: 32.
template <int KV>
__global__ void kv_tqt_hydrate_steps_kernel(const uint8_t* __restrict__ k_tqt, const uint8_t* __restrict__ v_tqt,
                                            const uint16_t* __restrict__ k_mu, const uint16_t* __restrict__ v_mu,
                                            uint16_t* __restrict__ stage_k, uint16_t* __restrict__ stage_v,
                                            const int32_t* __restrict__ sealed_end,
                                            const int32_t* __restrict__ page_table,
                                            const int32_t* __restrict__ step, int step_stride, int n_steps,
                                            int n_head_kv, int page_size) {
    if (sealed_end == nullptr) return;
    int32_t pos0 = INT_MAX;
    for (int i = 0; i < n_steps; ++i) {
        const int32_t p = __ldg(step + (long long) i * step_stride + kStepPos);
        if (p >= 0 && p < pos0) pos0 = p;
    }
    if (pos0 == INT_MAX) return;
    const int64_t m = (int64_t) blockIdx.y;
    if (m >= (int64_t) (pos0 & (kTqtStageBlock - 1))) return;
    const int64_t b0 = (int64_t) pos0 >> 6;
    if (__ldg(sealed_end + kTqtCtlTag0 + (int) (b0 & 1ll)) == (int32_t) b0) return;
    tqt_hydrate_row<KV>(k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, page_table, b0, m, (int) blockIdx.x, (int) threadIdx.x,
                        n_head_kv, page_size);
}

// Prefill range stage write: writes `count` tokens starting at `pos_start` from K/V into FP16 stage.
// If `sealed_end != nullptr`, also writes `*sealed_end = sealed_val`.
__global__ void kv_stage_tqt_range_kernel(uint16_t* __restrict__ stage_k, uint16_t* __restrict__ stage_v,
                                          int32_t* __restrict__ sealed_end, int32_t sealed_val,
                                          int64_t pos_start, const float* __restrict__ K, const float* __restrict__ V,
                                          int n_head_kv, int32_t* __restrict__ tags) {
    const int hkv     = (int) blockIdx.x;
    const int64_t t   = (int64_t) blockIdx.y;
    const bool is_v   = blockIdx.z != 0u;
    const int d       = (int) threadIdx.x;

    if (hkv == 0 && t == 0 && !is_v && d == 0 && sealed_end != nullptr) {
        *sealed_end = sealed_val;
    }

    const int64_t pos  = pos_start + t;
    if (tags != nullptr && hkv == 0 && !is_v && d == 0)   // rev 2.1: this half now holds block pos / 64
        tags[(int) ((pos >> 6) & 1)] = (int32_t) (pos >> 6);
    const float x      = (is_v ? V : K)[(t * n_head_kv + hkv) * 256 + d];
    const uint16_t h16 = __half_as_ushort(__float2half_rn(x));
    uint16_t* stg      = is_v ? stage_v : stage_k;
    const int64_t srow = (pos & (kTqtStageRows - 1)) * n_head_kv + hkv;
    stg[srow * 256 + d] = h16;
    if (pos < kTqtSinkRows) {
        const int64_t sink_row = (kTqtStageRows + pos) * n_head_kv + hkv;
        stg[sink_row * 256 + d] = h16;
    }
}

// Prefill single-block seal from FP16 stage: grid = (4 * n_head_kv, 64), block = 256 threads.
template <int KV>
__global__ void kv_seal_tqt_one_block_kernel(uint8_t* __restrict__ k_tqt, uint8_t* __restrict__ v_tqt,
                                             const uint16_t* __restrict__ k_mu, const uint16_t* __restrict__ v_mu,
                                             const uint16_t* __restrict__ stage_k, const uint16_t* __restrict__ stage_v,
                                             const int32_t* __restrict__ page_table, int64_t blk,
                                             int n_head_kv, int page_size,
                                             const __half2* __restrict__ enc_tbl) {
    extern __shared__ uint8_t smem_raw[];
    constexpr int WPB = 2 * KV;
    constexpr int BPH = 16 * KV + 4;

    const int lane_id = (int) blockIdx.x;
    const int blk128  = lane_id & 1;
    const int hkv     = (lane_id >> 1) % n_head_kv;
    const int is_v    = lane_id / (2 * n_head_kv);
    const int64_t m   = (int64_t) blockIdx.y;  // 0..63

    const int64_t cp   = (blk << 6) + m;
    const int64_t page = (int64_t) page_table[cp / page_size];
    if (page < 0) return;
    const int64_t off  = cp % page_size;
    const int64_t row  = (page * n_head_kv + hkv) * page_size + off;
    const int64_t buf0 = (blk & 1ll) << 6;

    const uint16_t* stg     = is_v ? stage_v : stage_k;
    const uint16_t* mu_tbl  = is_v ? v_mu : k_mu;
    const uint16_t* mu128   = mu_tbl ? (mu_tbl + ((blk * n_head_kv + hkv) * 256 + blk128 * 128)) : nullptr;
    const uint16_t* src_f16 = stg + (((buf0 + m) * n_head_kv + hkv) * 256 + blk128 * 128);
    uint8_t* dst_head       = (is_v ? v_tqt : k_tqt) + row * BPH;
    uint32_t* out_codes     = reinterpret_cast<uint32_t*>(dst_head) + blk128 * WPB;
    uint16_t* out_scale     = reinterpret_cast<uint16_t*>(dst_head + 16 * KV) + blk128;

    encode_block_128_cta<KV, true>(nullptr, src_f16, mu128, enc_tbl, out_codes, out_scale, smem_raw);
}

__global__ void tqt_set_sealed_end_kernel(int32_t* __restrict__ sealed_end, int32_t val) {
    *sealed_end = val;
}

// Fallback gather kernel (Zero-LUT + mu + FP16 open-page tail/sink): reads selected cells into FP16 scratch [id][kv_head][256].
template <int KV>
__global__ void kv_gather_tqt_kernel(const uint8_t* __restrict__ k_tqt, const uint8_t* __restrict__ v_tqt,
                                     const uint16_t* __restrict__ k_mu, const uint16_t* __restrict__ v_mu,
                                     const uint16_t* __restrict__ stage_k, const uint16_t* __restrict__ stage_v,
                                     const int32_t* __restrict__ sealed_end,
                                     const int32_t* __restrict__ page_table, const int32_t* __restrict__ ids,
                                     const int32_t* __restrict__ step, int max_ids, int n_head_kv, int page_size,
                                     uint16_t* __restrict__ k_scratch, uint16_t* __restrict__ v_scratch) {
    constexpr int BPH = 16 * KV + 4;
    const int width = step[kStepWidth];
    const int idx   = (int) blockIdx.x * blockDim.y + threadIdx.y;
    if (idx >= max_ids || idx >= width) return;
    const int lane  = threadIdx.x;  // 0..31 -> d0 = 8 * lane
    const int d0    = lane * 8;
    const int64_t cell = (int64_t) ids[idx];
    const int64_t se   = (stage_k != nullptr && sealed_end != nullptr) ? (int64_t) __ldg(sealed_end) : (int64_t) INT_MAX;
    const bool from_sink  = (stage_k != nullptr && stage_v != nullptr && cell < kTqtSinkRows);
    const bool from_stage = from_sink || (stage_k != nullptr && stage_v != nullptr && cell >= se);

    if (from_stage) {
        const int64_t sslot = from_sink ? (kTqtStageRows + cell) : (cell & (kTqtStageRows - 1));
        for (int hkv = 0; hkv < n_head_kv; ++hkv) {
            const int64_t srow = sslot * n_head_kv + hkv;
            const uint16_t* sk = stage_k + srow * 256 + d0;
            const uint16_t* sv = stage_v + srow * 256 + d0;
            uint16_t* dk = k_scratch + ((int64_t) idx * n_head_kv + hkv) * 256 + d0;
            uint16_t* dv = v_scratch + ((int64_t) idx * n_head_kv + hkv) * 256 + d0;
            *reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(sk);
            *reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(sv);
        }
        return;
    }

    const int64_t page = page_table[cell / page_size];
    const int64_t off  = cell % page_size;
    const int64_t blk  = cell >> 6;
    for (int hkv = 0; hkv < n_head_kv; ++hkv) {
        const int64_t row = (page * n_head_kv + hkv) * page_size + off;
        float fk[8], fv[8];
        load8_tqt_core<KV>(k_tqt + row * BPH, d0, fk);
        load8_tqt_core<KV>(v_tqt + row * BPH, d0, fv);
        const int64_t mu_off = (blk * n_head_kv + hkv) * 256 + d0;
        if (k_mu != nullptr) {
            for (int j = 0; j < 8; ++j) fk[j] += __half2float(__ushort_as_half(__ldg(k_mu + mu_off + j)));
        }
        if (v_mu != nullptr) {
            for (int j = 0; j < 8; ++j) fv[j] += __half2float(__ushort_as_half(__ldg(v_mu + mu_off + j)));
        }
        uint16_t* dk = k_scratch + ((int64_t) idx * n_head_kv + hkv) * 256 + d0;
        uint16_t* dv = v_scratch + ((int64_t) idx * n_head_kv + hkv) * 256 + d0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            dk[j] = __half_as_ushort(__float2half_rn(fk[j]));
            dv[j] = __half_as_ushort(__float2half_rn(fv[j]));
        }
    }
}

template <int KV>
__global__ void tqt_decode_rows_kernel(const uint8_t* __restrict__ src_packed, float* __restrict__ dst_f32,
                                       int64_t n_rows_256) {
    constexpr int BPH = 16 * KV + 4;
    const int64_t row = (int64_t) blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n_rows_256) return;
    const int d0 = threadIdx.x * 8;
    float out[8];
    load8_tqt_core<KV>(src_packed + row * BPH, d0, out);
    float* d = dst_f32 + row * 256 + d0;
#pragma unroll
    for (int j = 0; j < 8; ++j) d[j] = out[j];
}

constexpr size_t kEncSmemBytes4 = (1088 * 2 + 128) * sizeof(float) + 32 * 1024;  // 41,984 B (< 48 KiB default: 0 carveout flush & 2 CTAs/SM!)
constexpr size_t kEncSmemBytes5 = (1056 * 2 + 128) * sizeof(float) + 64 * 1024;  // 74,496 B (< 99 KiB sm_86 max)

}  // namespace

void tqt_init_encoder_tables() {
    std::call_once(g_enc_init_once, [] {
        cudaMalloc(&g_enc_tbl_kv4, (1u << 14) * sizeof(__half2));
        check_cuda("cudaMalloc enc_tbl_kv4");
        cudaMalloc(&g_enc_tbl_kv5, (1u << 15) * sizeof(__half2));
        check_cuda("cudaMalloc enc_tbl_kv5");

        build_enc_table_kernel<4><<<(1u << 14) / 256, 256>>>(g_enc_tbl_kv4);
        build_enc_table_kernel<5><<<(1u << 15) / 256, 256>>>(g_enc_tbl_kv5);
        check_cuda("build_enc_table");

        // Only KV=5 exceeds default 48 KiB SMEM; KV=4 fits in 41.0 KiB with ZERO sm_86 L1/SMEM carveout flush!
        cudaFuncSetAttribute(kv_append_tqt_batch_kernel<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kEncSmemBytes5);
        cudaFuncSetAttribute(kv_append_tqt_steps_direct_kernel<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kEncSmemBytes5);
        cudaFuncSetAttribute(kv_seal_tqt_steps_kernel<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kEncSmemBytes5);
        cudaFuncSetAttribute(kv_seal_tqt_one_block_kernel<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kEncSmemBytes5);
        check_cuda("cudaFuncSetAttribute enc smem");
        cudaDeviceSynchronize();
        check_cuda("init sync");
    });
}

void tqt_rot128_fwd_cuda(const float* src, float* dst, int64_t n_rows_256, void* stream) {
    if (n_rows_256 <= 0) return;
    const int64_t n_blk = n_rows_256 * 2;
    constexpr int rows_per_blk = 4;
    const dim3 grid((unsigned) ((n_blk + rows_per_blk - 1) / rows_per_blk));
    const dim3 block(32, rows_per_blk);
    tqt_rot128_kernel<false><<<grid, block, 0, (cudaStream_t) stream>>>(src, dst, n_blk);
    check_cuda("tqt_rot128_fwd");
}

void tqt_rot128_fwd_pair_cuda(float* k_buf, float* v_buf, int64_t n_rows_each_256, void* stream) {
    if (n_rows_each_256 <= 0) return;
    const int64_t n_blk = n_rows_each_256 * 2;
    constexpr int rows_per_blk = 4;
    const dim3 grid((unsigned) ((n_blk + rows_per_blk - 1) / rows_per_blk), 2u);
    const dim3 block(32, rows_per_blk);
    tqt_rot128_fwd_pair_kernel<<<grid, block, 0, (cudaStream_t) stream>>>(k_buf, v_buf, n_blk);
    check_cuda("tqt_rot128_fwd_pair");
}

void tqt_rot128_inv_cuda(const float* src, float* dst, int64_t n_rows_256, void* stream) {
    if (n_rows_256 <= 0) return;
    const int64_t n_blk = n_rows_256 * 2;
    constexpr int rows_per_blk = 4;
    const dim3 grid((unsigned) ((n_blk + rows_per_blk - 1) / rows_per_blk));
    const dim3 block(32, rows_per_blk);
    tqt_rot128_kernel<true><<<grid, block, 0, (cudaStream_t) stream>>>(src, dst, n_blk);
    check_cuda("tqt_rot128_inv");
}

void kv_append_tqt_steps(int kv_rate, uint8_t* k_tqt, uint8_t* v_tqt,
                         uint16_t* k_mu, uint16_t* v_mu,
                         uint16_t* stage_k, uint16_t* stage_v, int32_t* sealed_end,
                         const int32_t* page_table, const int32_t* step, int step_stride, int n_steps,
                         const float* kcur, const float* vcur, const TqtKvShapes& s, void* stream) {
    if (n_steps <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    if (stage_k != nullptr && stage_v != nullptr && sealed_end != nullptr) {
        {   // rev 2.1: a window that starts inside a block whose stage half moved on re-reads that block's rows hydrated
            const dim3 hgrid((unsigned) s.n_head_kv, (unsigned) (kTqtStageBlock - 1));
            if (kv_rate == 5)
                kv_tqt_hydrate_steps_kernel<5><<<hgrid, 32, 0, cs>>>(k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, sealed_end,
                                                                     page_table, step, step_stride, n_steps,
                                                                     (int) s.n_head_kv, (int) s.page_size);
            else
                kv_tqt_hydrate_steps_kernel<4><<<hgrid, 32, 0, cs>>>(k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, sealed_end,
                                                                     page_table, step, step_stride, n_steps,
                                                                     (int) s.n_head_kv, (int) s.page_size);
        }
        const dim3 sgrid((unsigned) s.n_head_kv, (unsigned) n_steps, 2u);
        kv_stage_tqt_steps_kernel<<<sgrid, 256, 0, cs>>>(
            stage_k, stage_v, sealed_end, step, step_stride, n_steps, kcur, vcur, (int) s.n_head_kv);
        if (k_mu != nullptr || v_mu != nullptr) {
            const dim3 mgrid((unsigned) s.n_head_kv, 2u);
            kv_tqt_mu_steps_kernel<<<mgrid, 256, 0, cs>>>(
                k_mu, v_mu, stage_k, stage_v, step, step_stride, n_steps, (int) s.n_head_kv);
        }
        const dim3 seal_grid((unsigned) (4 * s.n_head_kv), 8u, 1u);
        if (kv_rate == 5) {
            kv_seal_tqt_steps_kernel<5><<<seal_grid, 256, kEncSmemBytes5, cs>>>(
                k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, page_table, step, step_stride, n_steps,
                (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv5);
        } else {
            kv_seal_tqt_steps_kernel<4><<<seal_grid, 256, kEncSmemBytes4, cs>>>(
                k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, page_table, step, step_stride, n_steps,
                (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv4);
        }
        check_cuda("kv_append_tqt_steps(staged)");
        return;
    }
    const dim3 grid((unsigned) (4 * s.n_head_kv), (unsigned) n_steps);
    if (kv_rate == 5) {
        kv_append_tqt_steps_direct_kernel<5><<<grid, 256, kEncSmemBytes5, cs>>>(
            k_tqt, v_tqt, page_table, step, step_stride, kcur, vcur, (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv5);
    } else {
        kv_append_tqt_steps_direct_kernel<4><<<grid, 256, kEncSmemBytes4, cs>>>(
            k_tqt, v_tqt, page_table, step, step_stride, kcur, vcur, (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv4);
    }
    check_cuda("kv_append_tqt_steps(direct)");
}

void kv_append_tqt_step(int kv_rate, uint8_t* k_tqt, uint8_t* v_tqt,
                        uint16_t* k_mu, uint16_t* v_mu,
                        uint16_t* stage_k, uint16_t* stage_v, int32_t* sealed_end,
                        const int32_t* page_table, const int32_t* step, const float* kcur, const float* vcur,
                        const TqtKvShapes& s, void* stream) {
    kv_append_tqt_steps(kv_rate, k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, sealed_end, page_table, step, 0, 1, kcur, vcur, s, stream);
}

void kv_append_tqt_batch(int kv_rate, uint8_t* k_tqt, uint8_t* v_tqt,
                         uint16_t* k_mu, uint16_t* v_mu,
                         uint16_t* stage_k, uint16_t* stage_v, int32_t* sealed_end,
                         const int32_t* page_table, int64_t pos0, int64_t T, const float* K, const float* V,
                         const TqtKvShapes& s, void* stream) {
    if (T <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    if (stage_k == nullptr || stage_v == nullptr || sealed_end == nullptr) {
        const dim3 grid((unsigned) (4 * s.n_head_kv), (unsigned) T);
        if (kv_rate == 5) {
            kv_append_tqt_batch_kernel<5><<<grid, 256, kEncSmemBytes5, cs>>>(
                k_tqt, v_tqt, nullptr, nullptr, page_table, pos0, K, V, (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv5);
        } else {
            kv_append_tqt_batch_kernel<4><<<grid, 256, kEncSmemBytes4, cs>>>(
                k_tqt, v_tqt, nullptr, nullptr, page_table, pos0, K, V, (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv4);
        }
        check_cuda("kv_append_tqt_batch(direct)");
        return;
    }

    const int64_t pos_end    = pos0 + T;
    const int64_t se         = pos_end & ~((int64_t) kTqtStageBlock - 1);
    const int64_t first_full = (pos0 + kTqtStageBlock - 1) & ~((int64_t) kTqtStageBlock - 1);
    const int64_t stride_f   = (int64_t) s.n_head_kv * 256;
    bool updated_se          = false;

    // rev 2.1: the prefix hydrate runs FIRST, so it decides on the stage half's tag as the state left it (the sink write below
    // writes block 0's rows into half 0 too and sets its tag; ordered after the hydrate, it cannot hide a stale half).
    if ((pos0 & (kTqtStageBlock - 1)) != 0) {
        const int64_t b0      = pos0 >> 6;
        const int64_t n_exist = pos0 & (kTqtStageBlock - 1);
        const dim3 hgrid((unsigned) s.n_head_kv, (unsigned) n_exist);
        if (kv_rate == 5) {
            kv_tqt_hydrate_prefix_kernel<5><<<hgrid, 32, 0, cs>>>(
                k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, sealed_end, page_table, b0, (int) s.n_head_kv, (int) s.page_size);
        } else {
            kv_tqt_hydrate_prefix_kernel<4><<<hgrid, 32, 0, cs>>>(
                k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, sealed_end, page_table, b0, (int) s.n_head_kv, (int) s.page_size);
        }
    }

    // 0. Always stash lossless FP16 attention-sink page 0 ([0..63]) into stage[128..191] whenever [pos0, pos_end) touches < 64.
    if (pos0 < kTqtSinkRows) {
        const int64_t sink_end = (pos_end < kTqtSinkRows) ? pos_end : (int64_t) kTqtSinkRows;
        const int64_t n_sink   = sink_end - pos0;
        const dim3 skgrid((unsigned) s.n_head_kv, (unsigned) n_sink, 2u);
        kv_stage_tqt_range_kernel<<<skgrid, 256, 0, cs>>>(
            stage_k, stage_v, nullptr, 0, pos0, K, V, (int) s.n_head_kv, sealed_end + kTqtCtlTag0);
    }

    // 1. Prefix partial block (if pos0 is not 64-aligned): hydrated above (rev 2.1: by the half's tag; revision 2: if b0 was already
    //    sealed), then stage into open half and seal (with mean centering) if block completes.
    if ((pos0 & (kTqtStageBlock - 1)) != 0) {
        const int64_t b0         = pos0 >> 6;
        const int64_t block_end  = (b0 + 1) << 6;
        const int64_t prefix_end = (pos_end < block_end) ? pos_end : block_end;
        const int64_t n_pref     = prefix_end - pos0;
        const bool is_entire     = (prefix_end == pos_end);
        const dim3 pgrid((unsigned) s.n_head_kv, (unsigned) n_pref, 2u);
        kv_stage_tqt_range_kernel<<<pgrid, 256, 0, cs>>>(
            stage_k, stage_v, is_entire ? sealed_end : nullptr, (int32_t) se, pos0, K, V, (int) s.n_head_kv,
            sealed_end + kTqtCtlTag0);
        if (is_entire) updated_se = true;
        if (prefix_end == block_end) {
            if (k_mu != nullptr || v_mu != nullptr) {
                const dim3 mgrid((unsigned) s.n_head_kv, 2u);
                kv_tqt_mu_one_block_kernel<<<mgrid, 256, 0, cs>>>(k_mu, v_mu, stage_k, stage_v, b0, (int) s.n_head_kv);
            }
            const dim3 bgrid((unsigned) (4 * s.n_head_kv), (unsigned) kTqtStageBlock);
            if (kv_rate == 5) {
                kv_seal_tqt_one_block_kernel<5><<<bgrid, 256, kEncSmemBytes5, cs>>>(
                    k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, page_table, b0, (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv5);
            } else {
                kv_seal_tqt_one_block_kernel<4><<<bgrid, 256, kEncSmemBytes4, cs>>>(
                    k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, page_table, b0, (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv4);
            }
        }
    }

    // 2. Interior full 64-token blocks: compute per-block mean k_mu/v_mu, then encode centered residuals directly from FP32 K/V.
    if (se > first_full) {
        const int64_t n_full = se - first_full;
        const int64_t n_blks = n_full >> 6;
        const int64_t off_t  = first_full - pos0;
        if (k_mu != nullptr || v_mu != nullptr) {
            const dim3 mgrid((unsigned) s.n_head_kv, (unsigned) n_blks, 2u);
            kv_tqt_mu_batch_kernel<<<mgrid, 256, 0, cs>>>(
                k_mu, v_mu, K + off_t * stride_f, V + off_t * stride_f, first_full >> 6, (int) s.n_head_kv);
        }
        const dim3 grid((unsigned) (4 * s.n_head_kv), (unsigned) n_full);
        if (kv_rate == 5) {
            kv_append_tqt_batch_kernel<5><<<grid, 256, kEncSmemBytes5, cs>>>(
                k_tqt, v_tqt, k_mu, v_mu, page_table, first_full, K + off_t * stride_f, V + off_t * stride_f,
                (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv5);
        } else {
            kv_append_tqt_batch_kernel<4><<<grid, 256, kEncSmemBytes4, cs>>>(
                k_tqt, v_tqt, k_mu, v_mu, page_table, first_full, K + off_t * stride_f, V + off_t * stride_f,
                (int) s.n_head_kv, (int) s.page_size, g_enc_tbl_kv4);
        }
    }

    // 3. Trailing open partial block (< 64 tokens): stage into FP16 open-page buffer and publish `*sealed_end`.
    const int64_t tail_start = (pos0 > se) ? pos0 : se;
    if (tail_start >= first_full && tail_start < pos_end) {
        const int64_t n_tail = pos_end - tail_start;
        const int64_t off_t  = tail_start - pos0;
        const dim3 tgrid((unsigned) s.n_head_kv, (unsigned) n_tail, 2u);
        kv_stage_tqt_range_kernel<<<tgrid, 256, 0, cs>>>(
            stage_k, stage_v, sealed_end, (int32_t) se, tail_start,
            K + off_t * stride_f, V + off_t * stride_f, (int) s.n_head_kv, sealed_end + kTqtCtlTag0);
        updated_se = true;
    }

    if (!updated_se) {
        tqt_set_sealed_end_kernel<<<1, 1, 0, cs>>>(sealed_end, (int32_t) se);
    }
    check_cuda("kv_append_tqt_batch(staged)");
}

void kv_gather_tqt_step(int kv_rate, const uint8_t* k_tqt, const uint8_t* v_tqt,
                        const uint16_t* k_mu, const uint16_t* v_mu,
                        const uint16_t* stage_k, const uint16_t* stage_v, const int32_t* sealed_end,
                        const int32_t* page_table, const int32_t* ids, const int32_t* step, int64_t max_ids,
                        const TqtKvShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream) {
    if (max_ids <= 0) return;
    constexpr int rows_per_blk = 4;
    const dim3 grid((unsigned) ((max_ids + rows_per_blk - 1) / rows_per_blk));
    const dim3 block(32, rows_per_blk);
    if (kv_rate == 5) {
        kv_gather_tqt_kernel<5><<<grid, block, 0, (cudaStream_t) stream>>>(
            k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, sealed_end, page_table, ids, step, (int) max_ids,
            (int) s.n_head_kv, (int) s.page_size, k_scratch, v_scratch);
    } else {
        kv_gather_tqt_kernel<4><<<grid, block, 0, (cudaStream_t) stream>>>(
            k_tqt, v_tqt, k_mu, v_mu, stage_k, stage_v, sealed_end, page_table, ids, step, (int) max_ids,
            (int) s.n_head_kv, (int) s.page_size, k_scratch, v_scratch);
    }
    check_cuda("kv_gather_tqt_step");
}

void tqt_decode_rows_cuda(int kv_rate, const uint8_t* src_packed, float* dst_f32, int64_t n_rows_256, void* stream) {
    if (n_rows_256 <= 0) return;
    constexpr int rows_per_blk = 4;
    const dim3 grid((unsigned) ((n_rows_256 + rows_per_blk - 1) / rows_per_blk));
    const dim3 block(32, rows_per_blk);
    if (kv_rate == 5) {
        tqt_decode_rows_kernel<5><<<grid, block, 0, (cudaStream_t) stream>>>(src_packed, dst_f32, n_rows_256);
    } else {
        tqt_decode_rows_kernel<4><<<grid, block, 0, (cudaStream_t) stream>>>(src_packed, dst_f32, n_rows_256);
    }
    check_cuda("tqt_decode_rows");
}

}  // namespace tqt
