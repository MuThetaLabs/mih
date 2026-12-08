// tqt_kv_dual_attn.cu — QI2 Hadamard-Dual Register Attention over Zero-LUT TQT-KV (KV=4: 2.125 bpw, KV=5: 2.625 bpw).
//
// Zero lookup tables. Zero per-key Hadamard un-rotations. Zero decompressed K/V written to VRAM.
// Portable CUDA C++ targeting sm_80, sm_86, sm_89, sm_90, sm_120 (zero TensorLean-blocked ops).
//
// Key duality (exact):
//   <q, D_S1 H_128 (s_k * u_k)> == s_k * <H_128 D_S1 q, u_k>
// Value duality (exact):
//   sum_t w_t * D_S1 H_128 (s_v * u_v) == D_S1 H_128 (sum_t (w_t * s_v) * u_v)
//
// Build (auto-detect SM >= 80, e.g. sm_80/86/89/90/120):
//   nvcc -O3 -std=c++17 -arch=native --use_fast_math=false -shared -Xcompiler -fPIC tqt_kv_dual_attn.cu -o libtqt_kv_dual_attn.so

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace tqt_kv {

constexpr int kBlockSize = 128;
constexpr float kInvSqrt128 = 0.08838834764831845f;
__device__ constexpr uint32_t kS1[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};   // r2: device storage (nvcc 13.2 / MSVC rejects a host constexpr array in device code)
constexpr uint16_t kClampMaxF16 = 0x7BFFu;  // TQT-CLAMP-1 finite scale ceiling

template <int KV>
struct Rate {
    static_assert(KV == 4 || KV == 5, "TQT-KV supports KV=4 (2.125 bpw) and KV=5 (2.625 bpw)");
    static constexpr int L = 10 + KV;
    static constexpr uint32_t words_per_block = 2u * KV;
    static constexpr uint32_t bytes_per_block = 8u * KV;
    static constexpr uint32_t hmul = 0x9E3779B1u << (32 - L);
    static constexpr uint32_t hadd = 0x7F4A7C15u << (32 - L);
};

__device__ __forceinline__ uint32_t rotl16(uint32_t x) {
    return __funnelshift_l(x, x, 16);
}

__device__ __forceinline__ uint32_t hadd2_rn(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ float f16_bits_to_f32(uint16_t h) {
    uint16_t clamped = ((h & 0x7FFFu) > kClampMaxF16) ? kClampMaxF16 : h;
    return __half2float(__ushort_as_half(clamped));
}

template <int KV>
__device__ __forceinline__ void c2_window_values(uint32_t v, float& a, float& b) {
    const uint32_t x = v * Rate<KV>::hmul + Rate<KV>::hadd;
    const uint32_t y = rotl16(x);
    const uint32_t z = y * 0x2C1B3C6Du + 0x9E3779B9u;
    const uint32_t z2 = z * 0x297A2D39u + 0x7F4A7C15u;
    const uint32_t p = hadd2_rn((z & 0x8FFF8FFFu) ^ 0x3B603B60u, (z2 & 0x8FFF8FFFu) ^ 0x3B603B60u);
    a = __half2float(__ushort_as_half((unsigned short)(p & 0xFFFFu)));
    b = __half2float(__ushort_as_half((unsigned short)(p >> 16)));
}

template <int KV>
__device__ __forceinline__ uint32_t lane_stream_bits(const uint32_t* words, int lane) {
    const uint32_t b0 = 2u * (uint32_t)lane * (uint32_t)KV;
    const uint32_t q = b0 >> 5;
    const uint32_t q1 = (q + 1u == Rate<KV>::words_per_block) ? 0u : (q + 1u);
    return __funnelshift_r(words[q], words[q1], b0 & 31u);
}

__device__ __forceinline__ uint32_t s1_word(int q) {
    return q == 0 ? kS1[0] : (q == 1 ? kS1[1] : (q == 2 ? kS1[2] : kS1[3]));
}

__device__ __forceinline__ void warp_fwht128_in_place(float (&v)[4], int lane) {
    // 4-element in-lane butterfly
    const float a0 = __fadd_rn(v[0], v[1]);
    const float a1 = __fsub_rn(v[0], v[1]);
    const float a2 = __fadd_rn(v[2], v[3]);
    const float a3 = __fsub_rn(v[2], v[3]);
    v[0] = __fadd_rn(a0, a2);
    v[2] = __fsub_rn(a0, a2);
    v[1] = __fadd_rn(a1, a3);
    v[3] = __fsub_rn(a1, a3);

    // 5 cross-lane butterfly stages across warp (32 lanes x 4 elems = 128)
    #pragma unroll
    for (int m = 0; m < 5; ++m) {
        const float sgn = ((lane >> m) & 1) ? -1.0f : 1.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float partner = __shfl_xor_sync(0xFFFFFFFFu, v[j], 1 << m);
            v[j] = __fmaf_rn(v[j], sgn, partner);
        }
    }
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = __fadd_rn(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

// ---------------------------------------------------------------------------
// Kernel 1: Rotate query vector q ONCE per token (`H_128 D_S1 q * C_F32`)
// Grid: (n_q_heads * n_blocks_per_vec), Block: 32 threads (1 warp per 128-elem block)
// ---------------------------------------------------------------------------
extern "C" __global__ void tqt_kv_rotate_query_kernel(
    const float* __restrict__ q_in,    // [n_q_heads, n_blk, 128]
    float* __restrict__ q_rot_out,     // [n_q_heads, n_blk, 128]
    int total_blocks
) {
    const int blk = blockIdx.x;
    const int lane = threadIdx.x;
    if (blk >= total_blocks || lane >= 32) return;

    const float* src = q_in + (size_t)blk * kBlockSize + 4 * lane;
    float v[4];
    const uint32_t sw = s1_word(lane >> 3);
    const uint32_t sb = (uint32_t)(4 * lane) & 31u;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float sgn = ((sw >> (sb + (uint32_t)j)) & 1u) ? -1.0f : 1.0f;
        v[j] = __fmul_rn(src[j], sgn);
    }

    warp_fwht128_in_place(v, lane);

    float* dst = q_rot_out + (size_t)blk * kBlockSize + 4 * lane;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        dst[j] = __fmul_rn(v[j], kInvSqrt128);
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Hadamard-Dual Direct Register Attention (Online Softmax + Dual V)
// Grid: (n_q_heads), Block: 32 threads (1 warp per query head; head_dim = 256 -> 2 blocks)
// ZERO lookup tables, ZERO per-key Hadamard, ZERO per-value Hadamard, ZERO decompressed VRAM writes.
// ---------------------------------------------------------------------------
template <int KV>
__global__ void tqt_kv_dual_attn_head_kernel(
    const float* __restrict__ q_rot,       // [n_q_heads, 2, 128] (pre-rotated ONCE per token)
    const uint32_t* __restrict__ k_codes,  // [n_kv_heads, T, 2, 2*KV] u32
    const uint16_t* __restrict__ k_scales, // [n_kv_heads, T, 2] FP16 (TQT-CLAMP-1 <= 0x7BFF)
    const uint32_t* __restrict__ v_codes,  // [n_kv_heads, T, 2, 2*KV] u32
    const uint16_t* __restrict__ v_scales, // [n_kv_heads, T, 2] FP16 (TQT-CLAMP-1 <= 0x7BFF)
    const float* __restrict__ page_bias,   // optional [n_q_heads, n_pages] precomputed <q,m0>+<qP,c_p>, or nullptr
    float* __restrict__ out,               // [n_q_heads, 256]
    int n_q_heads,
    int n_kv_heads,
    int T,
    int page_size,
    float softmax_scale
) {
    const int hq = blockIdx.x;
    const int lane = threadIdx.x;
    if (hq >= n_q_heads || lane >= 32) return;

    const int gqa_ratio = n_q_heads / n_kv_heads;
    const int hkv = hq / gqa_ratio;

    // Load pre-rotated query registers (2 blocks x 4 floats/lane = 8 regs total)
    float qr0[4], qr1[4];
    const float* qp0 = q_rot + (size_t)(hq * 2 + 0) * kBlockSize + 4 * lane;
    const float* qp1 = q_rot + (size_t)(hq * 2 + 1) * kBlockSize + 4 * lane;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        qr0[j] = qp0[j];
        qr1[j] = qp1[j];
    }

    // Online softmax state + rotated Value accumulators (8 regs, NO per-value Hadamard!)
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    const int n_pages = (T + page_size - 1) / page_size;
    const size_t k_head_stride = (size_t)T * 2u * Rate<KV>::words_per_block;
    const size_t s_head_stride = (size_t)T * 2u;

    const uint32_t* kc_h = k_codes + (size_t)hkv * k_head_stride;
    const uint16_t* ks_h = k_scales + (size_t)hkv * s_head_stride;
    const uint32_t* vc_h = v_codes + (size_t)hkv * k_head_stride;
    const uint16_t* vs_h = v_scales + (size_t)hkv * s_head_stride;

    for (int t = 0; t < T; ++t) {
        // Block 0 (dims 0..127) direct register score
        const uint32_t* k0_w = kc_h + (size_t)(t * 2 + 0) * Rate<KV>::words_per_block;
        const uint32_t e0 = lane_stream_bits<KV>(k0_w, lane);
        float a0, b0, c0, d0;
        c2_window_values<KV>(e0, a0, b0);
        c2_window_values<KV>(e0 >> KV, c0, d0);
        float dot0 = __fmaf_rn(a0, qr0[0], __fmaf_rn(b0, qr0[1], __fmaf_rn(c0, qr0[2], __fmul_rn(d0, qr0[3]))));
        dot0 = __fmul_rn(warp_reduce_sum(dot0), f16_bits_to_f32(ks_h[t * 2 + 0]));

        // Block 1 (dims 128..255) direct register score
        const uint32_t* k1_w = kc_h + (size_t)(t * 2 + 1) * Rate<KV>::words_per_block;
        const uint32_t e1 = lane_stream_bits<KV>(k1_w, lane);
        float a1, b1, c1, d1;
        c2_window_values<KV>(e1, a1, b1);
        c2_window_values<KV>(e1 >> KV, c1, d1);
        float dot1 = __fmaf_rn(a1, qr1[0], __fmaf_rn(b1, qr1[1], __fmaf_rn(c1, qr1[2], __fmul_rn(d1, qr1[3]))));
        dot1 = __fmul_rn(warp_reduce_sum(dot1), f16_bits_to_f32(ks_h[t * 2 + 1]));

        float bias = 0.0f;
        if (page_bias != nullptr) {
            const int pg = t / page_size;
            bias = page_bias[hq * n_pages + pg];
        }
        const float logit = __fmul_rn(__fadd_rn(__fadd_rn(dot0, dot1), bias), softmax_scale);

        // Online softmax update (guarded at t == 0 to avoid underflow on -1e30f)
        const float m_new = (t == 0) ? logit : fmaxf(m_max, logit);
        const float alpha = (t == 0) ? 0.0f : expf(__fsub_rn(m_max, m_new));
        const float p_t = expf(__fsub_rn(logit, m_new));
        l_sum = __fmaf_rn(l_sum, alpha, p_t);
        m_max = m_new;

        // Dualized Value accumulation in rotated register space
        const uint32_t* v0_w = vc_h + (size_t)(t * 2 + 0) * Rate<KV>::words_per_block;
        const uint32_t ev0 = lane_stream_bits<KV>(v0_w, lane);
        float va0, vb0, vc0, vd0;
        c2_window_values<KV>(ev0, va0, vb0);
        c2_window_values<KV>(ev0 >> KV, vc0, vd0);
        const float wv0 = __fmul_rn(p_t, f16_bits_to_f32(vs_h[t * 2 + 0]));
        acc0[0] = __fmaf_rn(acc0[0], alpha, __fmul_rn(wv0, va0));
        acc0[1] = __fmaf_rn(acc0[1], alpha, __fmul_rn(wv0, vb0));
        acc0[2] = __fmaf_rn(acc0[2], alpha, __fmul_rn(wv0, vc0));
        acc0[3] = __fmaf_rn(acc0[3], alpha, __fmul_rn(wv0, vd0));

        const uint32_t* v1_w = vc_h + (size_t)(t * 2 + 1) * Rate<KV>::words_per_block;
        const uint32_t ev1 = lane_stream_bits<KV>(v1_w, lane);
        float va1, vb1, vc1, vd1;
        c2_window_values<KV>(ev1, va1, vb1);
        c2_window_values<KV>(ev1 >> KV, vc1, vd1);
        const float wv1 = __fmul_rn(p_t, f16_bits_to_f32(vs_h[t * 2 + 1]));
        acc1[0] = __fmaf_rn(acc1[0], alpha, __fmul_rn(wv1, va1));
        acc1[1] = __fmaf_rn(acc1[1], alpha, __fmul_rn(wv1, vb1));
        acc1[2] = __fmaf_rn(acc1[2], alpha, __fmul_rn(wv1, vc1));
        acc1[3] = __fmaf_rn(acc1[3], alpha, __fmul_rn(wv1, vd1));
    }

    // Normalize + ONE final Hadamard un-rotation per output head (D_S1 H_128 acc * C_F32)
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc0[j] = __fmul_rn(acc0[j], inv_l);
        acc1[j] = __fmul_rn(acc1[j], inv_l);
    }

    warp_fwht128_in_place(acc0, lane);
    warp_fwht128_in_place(acc1, lane);

    const uint32_t sw = s1_word(lane >> 3);
    const uint32_t sb = (uint32_t)(4 * lane) & 31u;
    float* dst0 = out + (size_t)hq * 256u + 4 * lane;
    float* dst1 = dst0 + kBlockSize;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float cs = ((sw >> (sb + (uint32_t)j)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
        dst0[j] = __fmul_rn(acc0[j], cs);
        dst1[j] = __fmul_rn(acc1[j], cs);
    }
}

extern "C" cudaError_t launch_tqt_kv_dual_attn(
    int kv_rate,
    const float* q_rot,
    const uint32_t* k_codes,
    const uint16_t* k_scales,
    const uint32_t* v_codes,
    const uint16_t* v_scales,
    const float* page_bias,
    float* out,
    int n_q_heads,
    int n_kv_heads,
    int T,
    int page_size,
    float softmax_scale,
    cudaStream_t stream
) {
    dim3 grid(n_q_heads);
    dim3 block(32);
    if (kv_rate == 4) {
        tqt_kv_dual_attn_head_kernel<4><<<grid, block, 0, stream>>>(
            q_rot, k_codes, k_scales, v_codes, v_scales, page_bias, out,
            n_q_heads, n_kv_heads, T, page_size, softmax_scale
        );
    } else if (kv_rate == 5) {
        tqt_kv_dual_attn_head_kernel<5><<<grid, block, 0, stream>>>(
            q_rot, k_codes, k_scales, v_codes, v_scales, page_bias, out,
            n_q_heads, n_kv_heads, T, page_size, softmax_scale
        );
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

}  // namespace tqt_kv
