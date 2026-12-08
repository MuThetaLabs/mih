// TQT-c2 Native Apple Silicon Metal Compute Shaders
// Clean-room implementation in Apple Metal Shading Language (zero LUTs, zero threadgroup LUTs).
//
// Attribution (Apache License, Version 2.0 — see NOTICE):
//   - Original 4-bit TQT format, block layout & c2 hash constants:
//     tqLLM by David Y. Tan & contributors (Apache-2.0) and TQV-12 / TQT by Scoobylolo.
//   - Bit-shift trellis & computed-codebook foundations:
//     QTIP (Tseng et al., 2024).
//
// Implements:
//   1. Standalone Zero-LUT Register-Decoded TQT-c2 Decode (KV = 4, 5, 6, 8 -> 2.125 / 2.625 / 3.125 / 4.125 bpw)
//      with TQT-CLAMP-1 (<= 0x7BFF) and exact lane-order 128-point Hadamard + S1 un-rotation.
//   2. Hadamard-Dual Activation Rotation: x_rot = (1/sqrt(128)) * H_128 * D_S1 * x (once per token).
//   3. Hadamard-Dual Fused TQT-c2 GEMV (KV = 4, 5, 6, 8; B = 1 and B = 4) with ZERO decompressed
//      weights written to unified memory and ZERO lookup tables.
//   4. Materialized FP16 and FP32 GEMV baselines on identical Metal command-buffer timing harness.

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

constant float kInvSqrt128 = 0.08838834764831845f;  // exact binary32 0x3DB504F3
constant uint32_t kS1[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};

// -----------------------------------------------------------------------------
// Core Zero-LUT TQT-c2 Arithmetic (identical bit-for-bit to ref/python/tqt/spec.py)
// -----------------------------------------------------------------------------

template <uint KV>
inline half2 tqt_c2_pair(uint32_t v) {
    constexpr uint32_t L = 10u + KV;
    constexpr uint32_t hmul = 0x9E3779B1u << (32u - L);
    constexpr uint32_t hadd = 0x7F4A7C15u << (32u - L);
    const uint32_t x  = v * hmul + hadd;
    const uint32_t y  = rotate(x, 16u);
    const uint32_t z  = y * 0x2C1B3C6Du + 0x9E3779B9u;
    const uint32_t z2 = z * 0x297A2D39u + 0x7F4A7C15u;
    const half2 h1 = as_type<half2>((z  & 0x8FFF8FFFu) ^ 0x3B603B60u);
    const half2 h2 = as_type<half2>((z2 & 0x8FFF8FFFu) ^ 0x3B603B60u);
    return h1 + h2;
}

inline float tqt_clamped_scale_f32(uint16_t raw_s) {
    // TQT-CLAMP-1: clamp any > 0x7BFF (Inf/NaN) magnitude to 0x7BFF (65504.0f)
    const uint16_t sc = ((raw_s & 0x7FFFu) > 0x7BFFu) ? 0x7BFFu : raw_s;
    return float(as_type<half>(sc));
}

inline uint32_t tqt_funnel_r(uint32_t lo, uint32_t hi, uint32_t sh) {
    return (sh == 0u) ? lo : ((lo >> sh) | (hi << (32u - sh)));
}

inline float4 tqt_s1_signs(uint lane) {
    const uint32_t sw = kS1[lane >> 3u];
    const uint32_t sb = (lane & 7u) * 4u;
    return float4(
        ((sw >> (sb + 0u)) & 1u) ? -1.0f : 1.0f,
        ((sw >> (sb + 1u)) & 1u) ? -1.0f : 1.0f,
        ((sw >> (sb + 2u)) & 1u) ? -1.0f : 1.0f,
        ((sw >> (sb + 3u)) & 1u) ? -1.0f : 1.0f
    );
}

inline float4 tqt_hadamard_128(float4 v, uint lane) {
    // In-lane 4-point Sylvester Hadamard
    const float a0 = v.x + v.y;
    const float a1 = v.x - v.y;
    const float a2 = v.z + v.w;
    const float a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);

    // 5 cross-lane SIMDgroup butterfly stages (32 lanes x 4 elems = 128)
    for (uint m = 0u; m < 5u; ++m) {
        const uint mask = 1u << m;
        const bool upper = ((lane >> m) & 1u) != 0u;
        const float4 p = float4(
            simd_shuffle_xor(v.x, mask),
            simd_shuffle_xor(v.y, mask),
            simd_shuffle_xor(v.z, mask),
            simd_shuffle_xor(v.w, mask)
        );
        v = upper ? (p - v) : (v + p);
    }
    return v;
}

// -----------------------------------------------------------------------------
// (a) Standalone Zero-LUT Register-Decoded TQT-c2 Decode Kernel
//     1 SIMDgroup (32 threads) per 128-weight block. 0 LUTs, 0 threadgroup mem.
// -----------------------------------------------------------------------------

struct DecodeParams {
    uint32_t n_blocks;
    uint32_t do_rot;  // 1 = Hadamard + S1 un-rotation (default), 0 = rotated basis only
};

template <uint KV>
inline void tqt_c2_decode_impl(
    const device uint32_t* codes,
    const device uint16_t* scales,
    device float4* out_f4,
    constant DecodeParams& params,
    uint tid_in_tg,
    uint tgid,
    uint tg_size
) {
    const uint simd_per_tg = tg_size >> 5u;
    const uint simd_id = tid_in_tg >> 5u;
    const uint lane = tid_in_tg & 31u;
    const uint blk = tgid * simd_per_tg + simd_id;
    if (blk >= params.n_blocks) return;

    constexpr uint WPB = 2u * KV;
    const device uint32_t* blk_codes = codes + size_t(blk) * WPB;

    // Coalesced load of the block's 2*KV code words across the SIMDgroup, then broadcast via shuffle
    const uint32_t my_word = (lane < WPB) ? blk_codes[lane] : 0u;
    const uint32_t b0 = 2u * lane * KV;
    const uint32_t q0 = b0 >> 5u;
    const uint32_t q1 = (q0 + 1u == WPB) ? 0u : (q0 + 1u);
    const uint32_t sh = b0 & 31u;
    const uint32_t w0 = simd_shuffle(my_word, q0);
    const uint32_t w1 = simd_shuffle(my_word, q1);
    const uint32_t E = tqt_funnel_r(w0, w1, sh);

    // Zero-LUT register decode of 2 windows -> 4 weights
    const half2 p0 = tqt_c2_pair<KV>(E);
    const half2 p1 = tqt_c2_pair<KV>(E >> KV);
    const float s = tqt_clamped_scale_f32(scales[blk]);

    float4 v = float4(
        float(p0.x) * s,
        float(p0.y) * s,
        float(p1.x) * s,
        float(p1.y) * s
    );

    if (params.do_rot != 0u) {
        v = tqt_hadamard_128(v, lane);
        const float4 sgn = tqt_s1_signs(lane);
        // Exact binary32: t = v * C_F32; negate if S1 bit set
        v = (v * kInvSqrt128) * sgn;
    }

    out_f4[size_t(blk) * 32u + lane] = v;
}

kernel void tqt_c2_decode_kv4(
    const device uint32_t* codes  [[buffer(0)]],
    const device uint16_t* scales [[buffer(1)]],
    device float4* out_f4         [[buffer(2)]],
    constant DecodeParams& params [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) { tqt_c2_decode_impl<4u>(codes, scales, out_f4, params, tid, tgid, tg_size); }

kernel void tqt_c2_decode_kv5(
    const device uint32_t* codes  [[buffer(0)]],
    const device uint16_t* scales [[buffer(1)]],
    device float4* out_f4         [[buffer(2)]],
    constant DecodeParams& params [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) { tqt_c2_decode_impl<5u>(codes, scales, out_f4, params, tid, tgid, tg_size); }

kernel void tqt_c2_decode_kv6(
    const device uint32_t* codes  [[buffer(0)]],
    const device uint16_t* scales [[buffer(1)]],
    device float4* out_f4         [[buffer(2)]],
    constant DecodeParams& params [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) { tqt_c2_decode_impl<6u>(codes, scales, out_f4, params, tid, tgid, tg_size); }

kernel void tqt_c2_decode_kv8(
    const device uint32_t* codes  [[buffer(0)]],
    const device uint16_t* scales [[buffer(1)]],
    device float4* out_f4         [[buffer(2)]],
    constant DecodeParams& params [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) { tqt_c2_decode_impl<8u>(codes, scales, out_f4, params, tid, tgid, tg_size); }

// -----------------------------------------------------------------------------
// (b.1) Hadamard-Dual Activation Rotation Kernel:
//       x_rot = (1 / sqrt(128)) * H_128 * D_S1 * x   (computed ONCE per token)
//       Grid: total_blocks = B * (K / 128), 1 SIMDgroup per 128-element block.
// -----------------------------------------------------------------------------

struct RotParams {
    uint32_t total_blocks;  // B * n_blk_k
};

kernel void tqt_rot_x_f32(
    const device float4* x_f4     [[buffer(0)]],
    device float4* xrot_f4        [[buffer(1)]],
    constant RotParams& params    [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    const uint simd_per_tg = tg_size >> 5u;
    const uint simd_id = tid >> 5u;
    const uint lane = tid & 31u;
    const uint blk = tgid * simd_per_tg + simd_id;
    if (blk >= params.total_blocks) return;

    const size_t idx = size_t(blk) * 32u + lane;
    float4 v = x_f4[idx] * tqt_s1_signs(lane);
    v = tqt_hadamard_128(v, lane);
    xrot_f4[idx] = v * kInvSqrt128;
}

// -----------------------------------------------------------------------------
// (b.2) Hadamard-Dual Fused TQT-c2 GEMV Kernel (B = 1 and B = 4)
//       ZERO decompressed weights written to unified memory, ZERO LUTs!
//
//       Each SIMDgroup processes 1 output row across K (n_blk_k blocks of 128),
//       unrolled 2 blocks per iteration so lanes 0..(4*KV-1) perform a single
//       coalesced 64-to-128-byte load of 2 consecutive blocks and share via
//       simd_shuffle (zero threadgroup memory, zero bank conflicts).
//       Wait: we also provide a 2-rows-per-SIMDgroup variant and a K-split
//       variant for benchmarking on M4 silicon!
// -----------------------------------------------------------------------------

struct GemvParams {
    uint32_t M;        // output rows (e.g., 512)
    uint32_t K;        // input cols (multiple of 128, e.g., 2048)
    uint32_t B;        // batch size (1 or 4)
    uint32_t n_blk_k;  // K / 128
};

// Variant 1: 1 SIMDgroup per row, ZERO simd_shuffle in K-loop!
// Direct L1-cached code & scale loads (0 cross-lane traffic in inner loop, minimal registers).
template <uint KV>
inline void tqt_c2_fgemv_b1_impl(
    const device uint32_t* codes,
    const device uint16_t* scales,
    const device float4* xrot_f4,
    device float* y_out,
    constant GemvParams& p,
    uint tid,
    uint tgid,
    uint tg_size
) {
    const uint simd_per_tg = tg_size >> 5u;
    const uint simd_id = tid >> 5u;
    const uint lane = tid & 31u;
    const uint row = tgid * simd_per_tg + simd_id;
    if (row >= p.M) return;

    constexpr uint WPB = 2u * KV;
    const uint32_t b0 = 2u * lane * KV;
    const uint32_t q0 = b0 >> 5u;
    const uint32_t q1 = (q0 + 1u == WPB) ? 0u : (q0 + 1u);
    const uint32_t rsh = b0 & 31u;
    const uint32_t lsh = (32u - rsh) & 31u;
    const uint32_t hi_mask = (rsh == 0u) ? 0u : 0xFFFFFFFFu;

    const uint n_blk = p.n_blk_k;
    const size_t row_blk_base = size_t(row) * n_blk;
    const device uint32_t* row_codes = codes + row_blk_base * WPB;
    const device uint16_t* row_scales = scales + row_blk_base;

    float acc = 0.0f;
    for (uint kb = 0u; kb < n_blk; ++kb) {
        const device uint32_t* bc = row_codes + kb * WPB;
        const uint32_t w0 = bc[q0];
        const uint32_t w1 = bc[q1];
        const uint32_t E = (w0 >> rsh) | ((w1 & hi_mask) << lsh);
        const half2 c01 = tqt_c2_pair<KV>(E);
        const half2 c23 = tqt_c2_pair<KV>(E >> KV);
        const float s = tqt_clamped_scale_f32(row_scales[kb]);
        const float4 xr = xrot_f4[kb * 32u + lane];
        float part = fma(float(c01.x), xr.x, float(c01.y) * xr.y);
        part = fma(float(c23.x), xr.z, part);
        part = fma(float(c23.y), xr.w, part);
        acc = fma(s, part, acc);
    }

    const float sum = simd_sum(acc);
    if (lane == 0u) {
        y_out[row] = sum;
    }
}

// Variant 2: 2-SIMDgroups-per-row K-split (B = 1), ZERO simd_shuffle in K-loop!
template <uint KV>
inline void tqt_c2_fgemv_b1_ksplit_impl(
    const device uint32_t* codes,
    const device uint16_t* scales,
    const device float4* xrot_f4,
    device float* y_out,
    constant GemvParams& p,
    threadgroup float* tg_partial,
    uint tid,
    uint tgid
) {
    const uint simd_id = tid >> 5u;       // 0..3
    const uint lane = tid & 31u;
    const uint local_row = simd_id >> 1u; // 0 or 1
    const uint k_half = simd_id & 1u;     // 0 or 1
    const uint row = tgid * 2u + local_row;
    if (row >= p.M) return;

    constexpr uint WPB = 2u * KV;
    const uint32_t b0 = 2u * lane * KV;
    const uint32_t q0 = b0 >> 5u;
    const uint32_t q1 = (q0 + 1u == WPB) ? 0u : (q0 + 1u);
    const uint32_t rsh = b0 & 31u;
    const uint32_t lsh = (32u - rsh) & 31u;
    const uint32_t hi_mask = (rsh == 0u) ? 0u : 0xFFFFFFFFu;

    const uint n_blk = p.n_blk_k;
    const uint half_blk = n_blk >> 1u;
    const uint kb_start = (k_half == 0u) ? 0u : half_blk;
    const uint kb_end = (k_half == 0u) ? half_blk : n_blk;

    const size_t row_blk_base = size_t(row) * n_blk;
    const device uint32_t* row_codes = codes + row_blk_base * WPB;
    const device uint16_t* row_scales = scales + row_blk_base;

    float acc = 0.0f;
    for (uint kb = kb_start; kb < kb_end; ++kb) {
        const device uint32_t* bc = row_codes + kb * WPB;
        const uint32_t w0 = bc[q0];
        const uint32_t w1 = bc[q1];
        const uint32_t E = (w0 >> rsh) | ((w1 & hi_mask) << lsh);
        const half2 c01 = tqt_c2_pair<KV>(E);
        const half2 c23 = tqt_c2_pair<KV>(E >> KV);
        const float s = tqt_clamped_scale_f32(row_scales[kb]);
        const float4 xr = xrot_f4[kb * 32u + lane];
        float part = fma(float(c01.x), xr.x, float(c01.y) * xr.y);
        part = fma(float(c23.x), xr.z, part);
        part = fma(float(c23.y), xr.w, part);
        acc = fma(s, part, acc);
    }

    const float sum = simd_sum(acc);
    if (lane == 0u) tg_partial[simd_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u && k_half == 0u) {
        y_out[row] = tg_partial[simd_id] + tg_partial[simd_id + 1u];
    }
}

// Batch B = 4 Fused GEMV: threadgroup-staged x_rot (2 KiB SRAM, ZERO L1 thrashing!),
// 8 rows per threadgroup (256 threads = 8 SIMDgroups), ZERO simd_shuffle in K-loop!
// Decodes each trellis codeword ONCE in registers, dots against all 4 rotated activations!
template <uint KV>
inline void tqt_c2_fgemv_b4_impl(
    const device uint32_t* codes,
    const device uint16_t* scales,
    const device float4* xrot_f4,  // [4, K/4]
    device float* y_out,           // [4, M]
    constant GemvParams& p,
    threadgroup float4* tg_x,      // [4 * 32] = 2 KiB
    uint tid,
    uint tgid,
    uint tg_size
) {
    const uint simd_per_tg = tg_size >> 5u;
    const uint simd_id = tid >> 5u;
    const uint lane = tid & 31u;
    const uint row = tgid * simd_per_tg + simd_id;
    const bool valid_row = (row < p.M);

    constexpr uint WPB = 2u * KV;
    const uint32_t b0 = 2u * lane * KV;
    const uint32_t q0 = b0 >> 5u;
    const uint32_t q1 = (q0 + 1u == WPB) ? 0u : (q0 + 1u);
    const uint32_t rsh = b0 & 31u;
    const uint32_t lsh = (32u - rsh) & 31u;
    const uint32_t hi_mask = (rsh == 0u) ? 0u : 0xFFFFFFFFu;

    const uint n_blk = p.n_blk_k;
    const uint x_stride = n_blk * 32u;
    const size_t row_blk_base = size_t(valid_row ? row : 0u) * n_blk;
    const device uint32_t* row_codes = codes + row_blk_base * WPB;
    const device uint16_t* row_scales = scales + row_blk_base;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint kb = 0u; kb < n_blk; ++kb) {
        // Cooperatively stage 4 x 128 floats (2 KiB) of x_rot into threadgroup SRAM
        if (simd_id < 4u) {
            tg_x[simd_id * 32u + lane] = xrot_f4[simd_id * x_stride + kb * 32u + lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid_row) {
            const device uint32_t* bc = row_codes + kb * WPB;
            const uint32_t w0 = bc[q0];
            const uint32_t w1 = bc[q1];
            const uint32_t E = (w0 >> rsh) | ((w1 & hi_mask) << lsh);
            const half2 c01 = tqt_c2_pair<KV>(E);
            const half2 c23 = tqt_c2_pair<KV>(E >> KV);
            const float s = tqt_clamped_scale_f32(row_scales[kb]);
            const float4 cf = float4(float(c01.x), float(c01.y), float(c23.x), float(c23.y)) * s;

            acc0 += dot(cf, tg_x[0u * 32u + lane]);
            acc1 += dot(cf, tg_x[1u * 32u + lane]);
            acc2 += dot(cf, tg_x[2u * 32u + lane]);
            acc3 += dot(cf, tg_x[3u * 32u + lane]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid_row) {
        const float s0 = simd_sum(acc0);
        const float s1 = simd_sum(acc1);
        const float s2 = simd_sum(acc2);
        const float s3 = simd_sum(acc3);
        if (lane == 0u) {
            y_out[0u * size_t(p.M) + row] = s0;
            y_out[1u * size_t(p.M) + row] = s1;
            y_out[2u * size_t(p.M) + row] = s2;
            y_out[3u * size_t(p.M) + row] = s3;
        }
    }
}

// Kernel instantiations for KV = 4, 5, 6, 8 (B=1, B=1 ksplit, B=4)
#define DEFINE_TQT_FGEMV_KERNELS(KV) \
kernel void tqt_c2_fgemv_b1_kv##KV( \
    const device uint32_t* codes  [[buffer(0)]], \
    const device uint16_t* scales [[buffer(1)]], \
    const device float4* xrot_f4  [[buffer(2)]], \
    device float* y_out           [[buffer(3)]], \
    constant GemvParams& params   [[buffer(4)]], \
    uint tid [[thread_position_in_threadgroup]], \
    uint tgid [[threadgroup_position_in_grid]], \
    uint tg_size [[threads_per_threadgroup]] \
) { tqt_c2_fgemv_b1_impl<KV##u>(codes, scales, xrot_f4, y_out, params, tid, tgid, tg_size); } \
\
kernel void tqt_c2_fgemv_b1_ksplit_kv##KV( \
    const device uint32_t* codes  [[buffer(0)]], \
    const device uint16_t* scales [[buffer(1)]], \
    const device float4* xrot_f4  [[buffer(2)]], \
    device float* y_out           [[buffer(3)]], \
    constant GemvParams& params   [[buffer(4)]], \
    uint tid [[thread_position_in_threadgroup]], \
    uint tgid [[threadgroup_position_in_grid]] \
) { \
    threadgroup float tg_partial[4]; \
    tqt_c2_fgemv_b1_ksplit_impl<KV##u>(codes, scales, xrot_f4, y_out, params, tg_partial, tid, tgid); \
} \
\
kernel void tqt_c2_fgemv_b4_kv##KV( \
    const device uint32_t* codes  [[buffer(0)]], \
    const device uint16_t* scales [[buffer(1)]], \
    const device float4* xrot_f4  [[buffer(2)]], \
    device float* y_out           [[buffer(3)]], \
    constant GemvParams& params   [[buffer(4)]], \
    uint tid [[thread_position_in_threadgroup]], \
    uint tgid [[threadgroup_position_in_grid]], \
    uint tg_size [[threads_per_threadgroup]] \
) { \
    threadgroup float4 tg_x[128]; \
    tqt_c2_fgemv_b4_impl<KV##u>(codes, scales, xrot_f4, y_out, params, tg_x, tid, tgid, tg_size); \
}

DEFINE_TQT_FGEMV_KERNELS(4)
DEFINE_TQT_FGEMV_KERNELS(5)
DEFINE_TQT_FGEMV_KERNELS(6)
DEFINE_TQT_FGEMV_KERNELS(8)

// -----------------------------------------------------------------------------
// (c) Materialized FP16 & FP32 GEMV Baselines (128-bit coalesced loads, B=1 & B=4)
// -----------------------------------------------------------------------------

kernel void baseline_gemv_fp16_b1(
    const device half4* W         [[buffer(0)]],
    const device float4* x        [[buffer(1)]],
    device float* y               [[buffer(2)]],
    constant GemvParams& p        [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    const uint simd_per_tg = tg_size >> 5u;
    const uint simd_id = tid >> 5u;
    const uint lane = tid & 31u;
    const uint row = tgid * simd_per_tg + simd_id;
    if (row >= p.M) return;

    const uint k4 = p.K >> 2u;
    const device half4* w_row = W + size_t(row) * k4;
    float acc = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        acc += dot(float4(w_row[i]), x[i]);
    }
    const float s = simd_sum(acc);
    if (lane == 0u) y[row] = s;
}

kernel void baseline_gemv_fp16_b4(
    const device half4* W         [[buffer(0)]],
    const device float4* x        [[buffer(1)]],
    device float* y               [[buffer(2)]],
    constant GemvParams& p        [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    const uint simd_per_tg = tg_size >> 5u;
    const uint simd_id = tid >> 5u;
    const uint lane = tid & 31u;
    const uint row = tgid * simd_per_tg + simd_id;
    if (row >= p.M) return;

    const uint k4 = p.K >> 2u;
    const device half4* w_row = W + size_t(row) * k4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        const float4 wv = float4(w_row[i]);
        a0 += dot(wv, x[0u * size_t(k4) + i]);
        a1 += dot(wv, x[1u * size_t(k4) + i]);
        a2 += dot(wv, x[2u * size_t(k4) + i]);
        a3 += dot(wv, x[3u * size_t(k4) + i]);
    }
    const float s0 = simd_sum(a0);
    const float s1 = simd_sum(a1);
    const float s2 = simd_sum(a2);
    const float s3 = simd_sum(a3);
    if (lane == 0u) {
        y[0u * size_t(p.M) + row] = s0;
        y[1u * size_t(p.M) + row] = s1;
        y[2u * size_t(p.M) + row] = s2;
        y[3u * size_t(p.M) + row] = s3;
    }
}

kernel void baseline_gemv_fp32_b1(
    const device float4* W        [[buffer(0)]],
    const device float4* x        [[buffer(1)]],
    device float* y               [[buffer(2)]],
    constant GemvParams& p        [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    const uint simd_per_tg = tg_size >> 5u;
    const uint simd_id = tid >> 5u;
    const uint lane = tid & 31u;
    const uint row = tgid * simd_per_tg + simd_id;
    if (row >= p.M) return;

    const uint k4 = p.K >> 2u;
    const device float4* w_row = W + size_t(row) * k4;
    float acc = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        acc += dot(w_row[i], x[i]);
    }
    const float s = simd_sum(acc);
    if (lane == 0u) y[row] = s;
}

kernel void baseline_gemv_fp32_b4(
    const device float4* W        [[buffer(0)]],
    const device float4* x        [[buffer(1)]],
    device float* y               [[buffer(2)]],
    constant GemvParams& p        [[buffer(3)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]]
) {
    const uint simd_per_tg = tg_size >> 5u;
    const uint simd_id = tid >> 5u;
    const uint lane = tid & 31u;
    const uint row = tgid * simd_per_tg + simd_id;
    if (row >= p.M) return;

    const uint k4 = p.K >> 2u;
    const device float4* w_row = W + size_t(row) * k4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint i = lane; i < k4; i += 32u) {
        const float4 wv = w_row[i];
        a0 += dot(wv, x[0u * size_t(k4) + i]);
        a1 += dot(wv, x[1u * size_t(k4) + i]);
        a2 += dot(wv, x[2u * size_t(k4) + i]);
        a3 += dot(wv, x[3u * size_t(k4) + i]);
    }
    const float s0 = simd_sum(a0);
    const float s1 = simd_sum(a1);
    const float s2 = simd_sum(a2);
    const float s3 = simd_sum(a3);
    if (lane == 0u) {
        y[0u * size_t(p.M) + row] = s0;
        y[1u * size_t(p.M) + row] = s1;
        y[2u * size_t(p.M) + row] = s2;
        y[3u * size_t(p.M) + row] = s3;
    }
}
