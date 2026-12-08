// TQT-KV (QI2) Native Apple Silicon Metal Compute Shaders
// Hadamard-Dual Register Attention + LSA-16/32 Page Centroid Residuals
// GQA-Grouped Shared KV Decode + 8-Way Butterfly Reduction + 2-Stage Split-K FlashDecoding
//
// Clean-room implementation in Apple Metal Shading Language.
// Zero lookup tables (0 global LUTs, 0 threadgroup LUTs).
// Zero decompressed K/V written to unified memory.
//
// Attribution (Apache License, Version 2.0 — see NOTICE):
//   - Original 4-bit TQT format, block layout & c2 hash constants:
//     tqLLM by David Y. Tan & contributors (Apache-2.0) and TQV-12 / TQT by Scoobylolo.
//   - Bit-shift trellis & computed-codebook foundations:
//     QTIP (Tseng et al., 2024).

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

constant float kInvSqrt128 = 0.08838834764831845f;  // exact binary32 0x3DB504F3
constant float kLog2E      = 1.4426950408889634f;   // log2(e) for native hardware exp2()
constant uint32_t kS1[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};

// -----------------------------------------------------------------------------
// Core Zero-LUT TQT-c2 Arithmetic & TQT-CLAMP-1 (<= 0x7BFF)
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
    const uint16_t sc = ((raw_s & 0x7FFFu) > 0x7BFFu) ? 0x7BFFu : raw_s;
    return float(as_type<half>(sc));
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

inline float4 tqt_fwht128(float4 v, uint lane) {
    const float a0 = v.x + v.y;
    const float a1 = v.x - v.y;
    const float a2 = v.z + v.w;
    const float a3 = v.z - v.w;
    v = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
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

// 8-way butterfly transpose-reduce across a 32-lane SIMDgroup:
// Input: each lane holds 8 partial sums (d0..d7).
// Output: lane l holds the full 32-lane sum of token (l & 7) using ONLY 9 shuffles (vs 40 for 8x simd_sum)!
inline float simd_reduce_8(
    float d0, float d1, float d2, float d3,
    float d4, float d5, float d6, float d7,
    uint lane
) {
    const bool b0 = (lane & 1u) != 0u;
    float s0 = (b0 ? d1 : d0) + simd_shuffle_xor(b0 ? d0 : d1, 1u);
    float s1 = (b0 ? d3 : d2) + simd_shuffle_xor(b0 ? d2 : d3, 1u);
    float s2 = (b0 ? d5 : d4) + simd_shuffle_xor(b0 ? d4 : d5, 1u);
    float s3 = (b0 ? d7 : d6) + simd_shuffle_xor(b0 ? d6 : d7, 1u);

    const bool b1 = (lane & 2u) != 0u;
    float t0 = (b1 ? s1 : s0) + simd_shuffle_xor(b1 ? s0 : s1, 2u);
    float t1 = (b1 ? s3 : s2) + simd_shuffle_xor(b1 ? s2 : s3, 2u);

    const bool b2 = (lane & 4u) != 0u;
    float val = (b2 ? t1 : t0) + simd_shuffle_xor(b2 ? t0 : t1, 4u);

    val += simd_shuffle_xor(val, 8u);
    val += simd_shuffle_xor(val, 16u);
    return val;
}

// -----------------------------------------------------------------------------
// Kernel 0: Rotate Query ONCE per token: q_rot = (1/sqrt(128)) * H_128 * D_S1 * q
// -----------------------------------------------------------------------------

struct RotQueryParams {
    uint32_t total_blocks;
};

kernel void tqt_kv_rotate_query(
    const device float4* q_in         [[buffer(0)]],
    device float4* q_rot_out          [[buffer(1)]],
    constant RotQueryParams& params   [[buffer(2)]],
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
    float4 v = q_in[idx] * tqt_s1_signs(lane);
    v = tqt_fwht128(v, lane);
    q_rot_out[idx] = v * kInvSqrt128;
}

// -----------------------------------------------------------------------------
// Shared Parameter Struct for 2-Stage GQA-Grouped Split-K Attention (head_dim = 256)
// -----------------------------------------------------------------------------

struct AttnParams {
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t gqa_ratio;      // n_q_heads / n_kv_heads (1..8; Qwen4 = 8)
    uint32_t T;              // sequence length
    uint32_t page_size;      // LSA page size (power of 2, e.g. 32 or 64)
    uint32_t page_shift;     // ctz(page_size) for zero-divide page indexing
    uint32_t n_pages;        // (T + page_size - 1) / page_size
    uint32_t n_splits;       // Split-K partitions across T
    uint32_t has_page_bias;  // 1 if Key LSA page_bias buffer is active
    uint32_t has_v_lsa;      // 1 if Value LSA centroid reconstruction is active
    uint32_t v_lsa_rank;     // LSA rank r <= 32 (e.g. 16 or 32)
    float    softmax_scale;  // 1 / sqrt(256) = 0.0625f
};

// -----------------------------------------------------------------------------
// Stage 1: Zero-Spill GQA-Grouped Shared-KV Split-K FlashDecoding
//          with 8-Way Butterfly Reduction (9 shuffles vs 40, 1 exp2 vs 8!)
// Grid:  (n_splits, n_kv_heads, 1)
// Block: 256 threads = 8 SIMDgroups (1 SIMDgroup per Q head, 8x shared KV decode)
// -----------------------------------------------------------------------------

template <uint KV>
inline void tqt_kv_splitk_stage1_impl(
    const device float4*   q_rot,        // [n_q_heads, 2, 32] float4
    const device uint32_t* k_codes,      // [n_kv_heads, T, 2, 2*KV] u32
    const device uint16_t* k_scales,     // [n_kv_heads, T, 2] u16
    const device uint32_t* v_codes,      // [n_kv_heads, T, 2, 2*KV] u32
    const device uint16_t* v_scales,     // [n_kv_heads, T, 2] u16
    const device float*    page_bias,    // [n_q_heads, n_pages] f32 (optional)
    const device half*     v_latents,    // [n_kv_heads, n_pages, v_lsa_rank] f16 (optional)
    device float*          partial_m,    // [n_q_heads, n_splits]
    device float*          partial_l,    // [n_q_heads, n_splits]
    device float4*         partial_acc,  // [n_q_heads, n_splits, 2, 32] float4
    device float*          partial_lat,  // [n_q_heads, n_splits, 32] f32 (optional)
    constant AttnParams&   p,
    threadgroup half4*     tg_k,         // [8 * 2 * 32] = 4,096 B
    threadgroup half4*     tg_v,         // [8 * 2 * 32] = 4,096 B
    threadgroup float2*    tg_sk,        // [8]          =    64 B
    threadgroup float2*    tg_sv,        // [8]          =    64 B
    uint tid,
    uint2 tgid
) {
    const uint split_id = tgid.x;
    const uint hkv = tgid.y;
    const uint simd_id = tid >> 5u;   // 0..7
    const uint lane = tid & 31u;      // 0..31

    const uint chunk = ((p.T + p.n_splits - 1u) / p.n_splits + 7u) & ~7u;
    const uint t_begin = min(split_id * chunk, p.T);
    const uint t_end   = min(t_begin + chunk, p.T);

    const bool active_q = (simd_id < p.gqa_ratio);
    const uint hq = hkv * p.gqa_ratio + simd_id;

    if (t_begin >= t_end) {
        if (active_q) {
            const size_t ps_idx = size_t(hq) * p.n_splits + split_id;
            if (lane == 0u) {
                partial_m[ps_idx] = -INFINITY;
                partial_l[ps_idx] = 0.0f;
            }
            partial_acc[(ps_idx * 2u + 0u) * 32u + lane] = float4(0.0f);
            partial_acc[(ps_idx * 2u + 1u) * 32u + lane] = float4(0.0f);
            if (p.has_v_lsa != 0u) partial_lat[ps_idx * 32u + lane] = 0.0f;
        }
        return;
    }

    const float scale_log2e = p.softmax_scale * kLog2E;
    float4 qr0 = float4(0.0f);
    float4 qr1 = float4(0.0f);
    if (active_q) {
        qr0 = q_rot[(size_t(hq) * 2u + 0u) * 32u + lane] * scale_log2e;
        qr1 = q_rot[(size_t(hq) * 2u + 1u) * 32u + lane] * scale_log2e;
    }

    constexpr uint WPB = 2u * KV;
    const uint32_t b0 = 2u * lane * KV;
    const uint32_t q0 = b0 >> 5u;
    const uint32_t q1 = (q0 + 1u == WPB) ? 0u : (q0 + 1u);
    const uint32_t rsh = b0 & 31u;
    const uint32_t lsh = (32u - rsh) & 31u;
    const uint32_t hi_mask = (rsh == 0u) ? 0u : 0xFFFFFFFFu;

    const size_t code_head_stride  = size_t(p.T) * 2u * WPB;
    const size_t scale_head_stride = size_t(p.T) * 2u;
    const device uint32_t* kc_h = k_codes  + size_t(hkv) * code_head_stride;
    const device uint16_t* ks_h = k_scales + size_t(hkv) * scale_head_stride;
    const device uint32_t* vc_h = v_codes  + size_t(hkv) * code_head_stride;
    const device uint16_t* vs_h = v_scales + size_t(hkv) * scale_head_stride;
    const device float*    pb_q = (p.has_page_bias != 0u && active_q)
                                  ? (page_bias + size_t(hq) * p.n_pages)
                                  : nullptr;
    const device half*     vl_h = (p.has_v_lsa != 0u)
                                  ? (v_latents + size_t(hkv) * p.n_pages * p.v_lsa_rank)
                                  : nullptr;
    const bool has_bias = (pb_q != nullptr);
    const bool has_vlsa = (vl_h != nullptr && lane < p.v_lsa_rank);

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float lat_acc = 0.0f;
    bool first_tile = true;

    const uint lane_tok = lane & 7u;
    uint cur_pg = 0xFFFFFFFFu;
    float cur_bias_s = 0.0f;
    float cur_vl = 0.0f;

    uint t0 = t_begin;
    for (; t0 + 8u <= t_end; t0 += 8u) {
        const uint my_t = t0 + simd_id;
        const size_t t_blk0 = size_t(my_t) * 2u;
        const size_t t_blk1 = t_blk0 + 1u;

        // Cooperatively decode BOTH K and V for 8 tokens ONCE (8x shared across G=8 Q heads!)
        {
            const device uint32_t* k0_w = kc_h + t_blk0 * WPB;
            const uint32_t ek0 = (k0_w[q0] >> rsh) | ((k0_w[q1] & hi_mask) << lsh);
            tg_k[(simd_id * 2u + 0u) * 32u + lane] = half4(tqt_c2_pair<KV>(ek0), tqt_c2_pair<KV>(ek0 >> KV));

            const device uint32_t* k1_w = kc_h + t_blk1 * WPB;
            const uint32_t ek1 = (k1_w[q0] >> rsh) | ((k1_w[q1] & hi_mask) << lsh);
            tg_k[(simd_id * 2u + 1u) * 32u + lane] = half4(tqt_c2_pair<KV>(ek1), tqt_c2_pair<KV>(ek1 >> KV));

            const device uint32_t* v0_w = vc_h + t_blk0 * WPB;
            const uint32_t ev0 = (v0_w[q0] >> rsh) | ((v0_w[q1] & hi_mask) << lsh);
            tg_v[(simd_id * 2u + 0u) * 32u + lane] = half4(tqt_c2_pair<KV>(ev0), tqt_c2_pair<KV>(ev0 >> KV));

            const device uint32_t* v1_w = vc_h + t_blk1 * WPB;
            const uint32_t ev1 = (v1_w[q0] >> rsh) | ((v1_w[q1] & hi_mask) << lsh);
            tg_v[(simd_id * 2u + 1u) * 32u + lane] = half4(tqt_c2_pair<KV>(ev1), tqt_c2_pair<KV>(ev1 >> KV));

            if (lane == 0u) {
                tg_sk[simd_id] = float2(tqt_clamped_scale_f32(ks_h[t_blk0]), tqt_clamped_scale_f32(ks_h[t_blk1]));
                tg_sv[simd_id] = float2(tqt_clamped_scale_f32(vs_h[t_blk0]), tqt_clamped_scale_f32(vs_h[t_blk1]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_q) {
            // Cache page_bias and v_latents across all 8-token tiles within the same page (8x fewer loads for pg=64!)
            if (has_bias || has_vlsa) {
                const uint pg = t0 >> p.page_shift;
                if (pg != cur_pg) {
                    cur_pg = pg;
                    if (has_bias) cur_bias_s = pb_q[pg] * scale_log2e;
                    if (has_vlsa) cur_vl = float(vl_h[size_t(pg) * p.v_lsa_rank + lane]);
                }
            }
            const float bias_s = has_bias ? cur_bias_s : 0.0f;

            // Partial dot products for all 8 tokens
            #define PART_DOT(K) \
                fma(dot(float4(tg_k[((K) * 2u + 0u) * 32u + lane]), qr0), tg_sk[(K)].x, \
                    dot(float4(tg_k[((K) * 2u + 1u) * 32u + lane]), qr1) * tg_sk[(K)].y)

            const float d0 = PART_DOT(0u);
            const float d1 = PART_DOT(1u);
            const float d2 = PART_DOT(2u);
            const float d3 = PART_DOT(3u);
            const float d4 = PART_DOT(4u);
            const float d5 = PART_DOT(5u);
            const float d6 = PART_DOT(6u);
            const float d7 = PART_DOT(7u);
            #undef PART_DOT

            // 8-way butterfly reduce: ONLY 9 shuffles (vs 40)! Lane l gets exact logit for token (l & 7).
            const float my_lg = simd_reduce_8(d0, d1, d2, d3, d4, d5, d6, d7, lane) + bias_s;

            // Tile max across 8-lane sub-group (ONLY 3 shuffles!)
            float m_tile = max(my_lg, simd_shuffle_xor(my_lg, 1u));
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, 2u));
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, 4u));

            const float m_new = first_tile ? m_tile : max(m_max, m_tile);
            const float alpha = first_tile ? 0.0f : exp2(m_max - m_new);
            first_tile = false;
            m_max = m_new;

            // ONLY 1 exp2() per thread (instead of 8!)
            const float my_p = exp2(my_lg - m_new);
            float p_sum = my_p + simd_shuffle_xor(my_p, 1u);
            p_sum += simd_shuffle_xor(p_sum, 2u);
            p_sum += simd_shuffle_xor(p_sum, 4u);

            l_sum = fma(l_sum, alpha, p_sum);
            acc0 *= alpha;
            acc1 *= alpha;

            // Multiply probability by V-scale ONCE per token before broadcasting!
            const float2 my_sv = tg_sv[lane_tok];
            const float my_w0 = my_p * my_sv.x;
            const float my_w1 = my_p * my_sv.y;

            #define ACCUM_V(K) { \
                const float w0 = simd_shuffle(my_w0, (K)); \
                const float w1 = simd_shuffle(my_w1, (K)); \
                acc0 = fma(float4(tg_v[((K) * 2u + 0u) * 32u + lane]), w0, acc0); \
                acc1 = fma(float4(tg_v[((K) * 2u + 1u) * 32u + lane]), w1, acc1); \
            }
            ACCUM_V(0u);
            ACCUM_V(1u);
            ACCUM_V(2u);
            ACCUM_V(3u);
            ACCUM_V(4u);
            ACCUM_V(5u);
            ACCUM_V(6u);
            ACCUM_V(7u);
            #undef ACCUM_V

            if (has_vlsa) {
                lat_acc = fma(lat_acc, alpha, p_sum * cur_vl);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Tail < 8 tokens
    if (t0 < t_end) {
        const uint tile_n = t_end - t0;
        const uint my_t = t0 + simd_id;
        if (simd_id < tile_n) {
            const size_t t_blk0 = size_t(my_t) * 2u;
            const size_t t_blk1 = t_blk0 + 1u;

            const device uint32_t* k0_w = kc_h + t_blk0 * WPB;
            const uint32_t ek0 = (k0_w[q0] >> rsh) | ((k0_w[q1] & hi_mask) << lsh);
            tg_k[(simd_id * 2u + 0u) * 32u + lane] = half4(tqt_c2_pair<KV>(ek0), tqt_c2_pair<KV>(ek0 >> KV));

            const device uint32_t* k1_w = kc_h + t_blk1 * WPB;
            const uint32_t ek1 = (k1_w[q0] >> rsh) | ((k1_w[q1] & hi_mask) << lsh);
            tg_k[(simd_id * 2u + 1u) * 32u + lane] = half4(tqt_c2_pair<KV>(ek1), tqt_c2_pair<KV>(ek1 >> KV));

            const device uint32_t* v0_w = vc_h + t_blk0 * WPB;
            const uint32_t ev0 = (v0_w[q0] >> rsh) | ((v0_w[q1] & hi_mask) << lsh);
            tg_v[(simd_id * 2u + 0u) * 32u + lane] = half4(tqt_c2_pair<KV>(ev0), tqt_c2_pair<KV>(ev0 >> KV));

            const device uint32_t* v1_w = vc_h + t_blk1 * WPB;
            const uint32_t ev1 = (v1_w[q0] >> rsh) | ((v1_w[q1] & hi_mask) << lsh);
            tg_v[(simd_id * 2u + 1u) * 32u + lane] = half4(tqt_c2_pair<KV>(ev1), tqt_c2_pair<KV>(ev1 >> KV));

            if (lane == 0u) {
                tg_sk[simd_id] = float2(tqt_clamped_scale_f32(ks_h[t_blk0]), tqt_clamped_scale_f32(ks_h[t_blk1]));
                tg_sv[simd_id] = float2(tqt_clamped_scale_f32(vs_h[t_blk0]), tqt_clamped_scale_f32(vs_h[t_blk1]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_q) {
            for (uint k = 0u; k < tile_n; ++k) {
                const float2 sk = tg_sk[k];
                const float bias_s = has_bias ? (pb_q[(t0 + k) >> p.page_shift] * scale_log2e) : 0.0f;
                const float lg = simd_sum(fma(dot(float4(tg_k[(k * 2u + 0u) * 32u + lane]), qr0), sk.x,
                                              dot(float4(tg_k[(k * 2u + 1u) * 32u + lane]), qr1) * sk.y)) + bias_s;
                const float m_new = first_tile ? lg : max(m_max, lg);
                const float alpha = first_tile ? 0.0f : exp2(m_max - m_new);
                const float pk = exp2(lg - m_new);
                first_tile = false;
                m_max = m_new;
                l_sum = fma(l_sum, alpha, pk);
                const float2 sv = tg_sv[k];
                acc0 = fma(acc0, alpha, float4(tg_v[(k * 2u + 0u) * 32u + lane]) * (pk * sv.x));
                acc1 = fma(acc1, alpha, float4(tg_v[(k * 2u + 1u) * 32u + lane]) * (pk * sv.y));
                if (has_vlsa) {
                    const uint pg = (t0 + k) >> p.page_shift;
                    lat_acc = fma(lat_acc, alpha, pk * float(vl_h[size_t(pg) * p.v_lsa_rank + lane]));
                }
            }
        }
    }

    if (active_q) {
        const size_t ps_idx = size_t(hq) * p.n_splits + split_id;
        if (lane == 0u) {
            partial_m[ps_idx] = m_max;
            partial_l[ps_idx] = l_sum;
        }
        partial_acc[(ps_idx * 2u + 0u) * 32u + lane] = acc0;
        partial_acc[(ps_idx * 2u + 1u) * 32u + lane] = acc1;
        if (p.has_v_lsa != 0u) partial_lat[ps_idx * 32u + lane] = lat_acc;
    }
}

kernel void tqt_kv_splitk_stage1_kv4(
    const device float4*   q_rot        [[buffer(0)]],
    const device uint32_t* k_codes      [[buffer(1)]],
    const device uint16_t* k_scales     [[buffer(2)]],
    const device uint32_t* v_codes      [[buffer(3)]],
    const device uint16_t* v_scales     [[buffer(4)]],
    const device float*    page_bias    [[buffer(5)]],
    const device half*     v_latents    [[buffer(6)]],
    device float*          partial_m    [[buffer(7)]],
    device float*          partial_l    [[buffer(8)]],
    device float4*         partial_acc  [[buffer(9)]],
    device float*          partial_lat  [[buffer(10)]],
    constant AttnParams&   params       [[buffer(11)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup half4 tg_k[8 * 2 * 32];
    threadgroup half4 tg_v[8 * 2 * 32];
    threadgroup float2 tg_sk[8];
    threadgroup float2 tg_sv[8];
    tqt_kv_splitk_stage1_impl<4u>(
        q_rot, k_codes, k_scales, v_codes, v_scales, page_bias, v_latents,
        partial_m, partial_l, partial_acc, partial_lat, params,
        tg_k, tg_v, tg_sk, tg_sv, tid.x, tgid
    );
}

kernel void tqt_kv_splitk_stage1_kv5(
    const device float4*   q_rot        [[buffer(0)]],
    const device uint32_t* k_codes      [[buffer(1)]],
    const device uint16_t* k_scales     [[buffer(2)]],
    const device uint32_t* v_codes      [[buffer(3)]],
    const device uint16_t* v_scales     [[buffer(4)]],
    const device float*    page_bias    [[buffer(5)]],
    const device half*     v_latents    [[buffer(6)]],
    device float*          partial_m    [[buffer(7)]],
    device float*          partial_l    [[buffer(8)]],
    device float4*         partial_acc  [[buffer(9)]],
    device float*          partial_lat  [[buffer(10)]],
    constant AttnParams&   params       [[buffer(11)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup half4 tg_k[8 * 2 * 32];
    threadgroup half4 tg_v[8 * 2 * 32];
    threadgroup float2 tg_sk[8];
    threadgroup float2 tg_sv[8];
    tqt_kv_splitk_stage1_impl<5u>(
        q_rot, k_codes, k_scales, v_codes, v_scales, page_bias, v_latents,
        partial_m, partial_l, partial_acc, partial_lat, params,
        tg_k, tg_v, tg_sk, tg_sv, tid.x, tgid
    );
}

// -----------------------------------------------------------------------------
// Stage 2: Log-Sum-Exp Combine + ONE Final Sylvester Hadamard Un-Rotation per Head
// -----------------------------------------------------------------------------

kernel void tqt_kv_splitk_stage2_combine(
    const device float*  partial_m    [[buffer(0)]],
    const device float*  partial_l    [[buffer(1)]],
    const device float4* partial_acc  [[buffer(2)]],
    const device float*  partial_lat  [[buffer(3)]],
    const device half*   v_mean       [[buffer(4)]],
    const device half*   v_basis      [[buffer(5)]],
    device float4*       out_f4       [[buffer(6)]],
    constant AttnParams& p            [[buffer(7)]],
    uint lane [[thread_position_in_threadgroup]],
    uint hq   [[threadgroup_position_in_grid]]
) {
    if (hq >= p.n_q_heads) return;

    const size_t base_ps = size_t(hq) * p.n_splits;

    float m_global = -INFINITY;
    for (uint s = lane; s < p.n_splits; s += 32u) {
        m_global = max(m_global, partial_m[base_ps + s]);
    }
    m_global = simd_max(m_global);

    float l_global = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    float lat_global = 0.0f;

    for (uint s = 0u; s < p.n_splits; ++s) {
        const float ls = partial_l[base_ps + s];
        if (ls > 0.0f) {
            const float w = exp2(partial_m[base_ps + s] - m_global);
            l_global = fma(ls, w, l_global);
            const size_t ps_idx = base_ps + s;
            acc0 = fma(partial_acc[(ps_idx * 2u + 0u) * 32u + lane], w, acc0);
            acc1 = fma(partial_acc[(ps_idx * 2u + 1u) * 32u + lane], w, acc1);
            if (p.has_v_lsa != 0u) {
                lat_global = fma(partial_lat[ps_idx * 32u + lane], w, lat_global);
            }
        }
    }

    const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    acc0 *= inv_l;
    acc1 *= inv_l;
    lat_global *= inv_l;

    acc0 = tqt_fwht128(acc0, lane);
    acc1 = tqt_fwht128(acc1, lane);
    const float4 cs = tqt_s1_signs(lane) * kInvSqrt128;
    float4 out0 = acc0 * cs;
    float4 out1 = acc1 * cs;

    if (p.has_v_lsa != 0u) {
        threadgroup float tg_lat[32];
        tg_lat[lane] = lat_global;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint hkv = hq / p.gqa_ratio;
        const device half* vm = v_mean + size_t(hkv) * 256u;
        const device half* vb = v_basis + size_t(hkv) * 256u * p.v_lsa_rank;
        const uint r = p.v_lsa_rank;

        float4 base0 = float4(float(vm[lane * 4u + 0u]), float(vm[lane * 4u + 1u]),
                              float(vm[lane * 4u + 2u]), float(vm[lane * 4u + 3u]));
        float4 base1 = float4(float(vm[128u + lane * 4u + 0u]), float(vm[128u + lane * 4u + 1u]),
                              float(vm[128u + lane * 4u + 2u]), float(vm[128u + lane * 4u + 3u]));

        for (uint j = 0u; j < r; ++j) {
            const float lj = tg_lat[j];
            const uint d0 = lane * 4u;
            const uint d1 = 128u + lane * 4u;
            base0.x = fma(lj, float(vb[(d0 + 0u) * r + j]), base0.x);
            base0.y = fma(lj, float(vb[(d0 + 1u) * r + j]), base0.y);
            base0.z = fma(lj, float(vb[(d0 + 2u) * r + j]), base0.z);
            base0.w = fma(lj, float(vb[(d0 + 3u) * r + j]), base0.w);
            base1.x = fma(lj, float(vb[(d1 + 0u) * r + j]), base1.x);
            base1.y = fma(lj, float(vb[(d1 + 1u) * r + j]), base1.y);
            base1.z = fma(lj, float(vb[(d1 + 2u) * r + j]), base1.z);
            base1.w = fma(lj, float(vb[(d1 + 3u) * r + j]), base1.w);
        }
        out0 += base0;
        out1 += base1;
    }

    out_f4[(size_t(hq) * 2u + 0u) * 32u + lane] = out0;
    out_f4[(size_t(hq) * 2u + 1u) * 32u + lane] = out1;
}

// -----------------------------------------------------------------------------
// Apples-to-Apples GQA-Grouped Split-K FlashDecoding FP16 Baseline (with 8-way butterfly!)
// -----------------------------------------------------------------------------

kernel void fp16_gqa_splitk_stage1(
    const device float4* q_in         [[buffer(0)]],
    const device half4*  k_fp16       [[buffer(1)]],
    const device half4*  v_fp16       [[buffer(2)]],
    device float*        partial_m    [[buffer(3)]],
    device float*        partial_l    [[buffer(4)]],
    device float4*       partial_acc  [[buffer(5)]],
    constant AttnParams& p            [[buffer(6)]],
    uint2 tid_v [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    threadgroup half4 tg_k[8 * 2 * 32];
    threadgroup half4 tg_v[8 * 2 * 32];

    const uint tid = tid_v.x;
    const uint split_id = tgid.x;
    const uint hkv = tgid.y;
    const uint simd_id = tid >> 5u;
    const uint lane = tid & 31u;

    const uint chunk = ((p.T + p.n_splits - 1u) / p.n_splits + 7u) & ~7u;
    const uint t_begin = min(split_id * chunk, p.T);
    const uint t_end   = min(t_begin + chunk, p.T);

    const bool active_q = (simd_id < p.gqa_ratio);
    const uint hq = hkv * p.gqa_ratio + simd_id;

    if (t_begin >= t_end) {
        if (active_q) {
            const size_t ps_idx = size_t(hq) * p.n_splits + split_id;
            if (lane == 0u) { partial_m[ps_idx] = -INFINITY; partial_l[ps_idx] = 0.0f; }
            partial_acc[(ps_idx * 2u + 0u) * 32u + lane] = float4(0.0f);
            partial_acc[(ps_idx * 2u + 1u) * 32u + lane] = float4(0.0f);
        }
        return;
    }

    const float scale_log2e = p.softmax_scale * kLog2E;
    float4 q0 = float4(0.0f);
    float4 q1 = float4(0.0f);
    if (active_q) {
        q0 = q_in[(size_t(hq) * 2u + 0u) * 32u + lane] * scale_log2e;
        q1 = q_in[(size_t(hq) * 2u + 1u) * 32u + lane] * scale_log2e;
    }

    const size_t head_stride_h4 = size_t(p.T) * 64u;
    const device half4* kh = k_fp16 + size_t(hkv) * head_stride_h4;
    const device half4* vh = v_fp16 + size_t(hkv) * head_stride_h4;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    bool first_tile = true;

    uint t0 = t_begin;
    for (; t0 + 8u <= t_end; t0 += 8u) {
        const size_t tok_off = size_t(t0 + simd_id) * 64u;
        tg_k[(simd_id * 2u + 0u) * 32u + lane] = kh[tok_off + lane];
        tg_k[(simd_id * 2u + 1u) * 32u + lane] = kh[tok_off + 32u + lane];
        tg_v[(simd_id * 2u + 0u) * 32u + lane] = vh[tok_off + lane];
        tg_v[(simd_id * 2u + 1u) * 32u + lane] = vh[tok_off + 32u + lane];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_q) {
            #define PART_FP16(K) \
                (dot(float4(tg_k[((K) * 2u + 0u) * 32u + lane]), q0) + \
                 dot(float4(tg_k[((K) * 2u + 1u) * 32u + lane]), q1))
            const float d0 = PART_FP16(0u);
            const float d1 = PART_FP16(1u);
            const float d2 = PART_FP16(2u);
            const float d3 = PART_FP16(3u);
            const float d4 = PART_FP16(4u);
            const float d5 = PART_FP16(5u);
            const float d6 = PART_FP16(6u);
            const float d7 = PART_FP16(7u);
            #undef PART_FP16

            const float my_lg = simd_reduce_8(d0, d1, d2, d3, d4, d5, d6, d7, lane);
            float m_tile = max(my_lg, simd_shuffle_xor(my_lg, 1u));
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, 2u));
            m_tile = max(m_tile, simd_shuffle_xor(m_tile, 4u));

            const float m_new = first_tile ? m_tile : max(m_max, m_tile);
            const float alpha = first_tile ? 0.0f : exp2(m_max - m_new);
            first_tile = false;
            m_max = m_new;

            const float my_p = exp2(my_lg - m_new);
            float p_sum = my_p + simd_shuffle_xor(my_p, 1u);
            p_sum += simd_shuffle_xor(p_sum, 2u);
            p_sum += simd_shuffle_xor(p_sum, 4u);

            l_sum = fma(l_sum, alpha, p_sum);
            acc0 *= alpha;
            acc1 *= alpha;

            #define ACCUM_FP16(K) { \
                const float pk = simd_shuffle(my_p, (K)); \
                acc0 = fma(float4(tg_v[((K) * 2u + 0u) * 32u + lane]), pk, acc0); \
                acc1 = fma(float4(tg_v[((K) * 2u + 1u) * 32u + lane]), pk, acc1); \
            }
            ACCUM_FP16(0u);
            ACCUM_FP16(1u);
            ACCUM_FP16(2u);
            ACCUM_FP16(3u);
            ACCUM_FP16(4u);
            ACCUM_FP16(5u);
            ACCUM_FP16(6u);
            ACCUM_FP16(7u);
            #undef ACCUM_FP16
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (t0 < t_end) {
        const uint tile_n = t_end - t0;
        if (simd_id < tile_n) {
            const size_t tok_off = size_t(t0 + simd_id) * 64u;
            tg_k[(simd_id * 2u + 0u) * 32u + lane] = kh[tok_off + lane];
            tg_k[(simd_id * 2u + 1u) * 32u + lane] = kh[tok_off + 32u + lane];
            tg_v[(simd_id * 2u + 0u) * 32u + lane] = vh[tok_off + lane];
            tg_v[(simd_id * 2u + 1u) * 32u + lane] = vh[tok_off + 32u + lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active_q) {
            for (uint k = 0u; k < tile_n; ++k) {
                const float lg = simd_sum(dot(float4(tg_k[(k * 2u + 0u) * 32u + lane]), q0) +
                                          dot(float4(tg_k[(k * 2u + 1u) * 32u + lane]), q1));
                const float m_new = first_tile ? lg : max(m_max, lg);
                const float alpha = first_tile ? 0.0f : exp2(m_max - m_new);
                const float pk = exp2(lg - m_new);
                first_tile = false;
                m_max = m_new;
                l_sum = fma(l_sum, alpha, pk);
                acc0 = fma(acc0, alpha, float4(tg_v[(k * 2u + 0u) * 32u + lane]) * pk);
                acc1 = fma(acc1, alpha, float4(tg_v[(k * 2u + 1u) * 32u + lane]) * pk);
            }
        }
    }

    if (active_q) {
        const size_t ps_idx = size_t(hq) * p.n_splits + split_id;
        if (lane == 0u) { partial_m[ps_idx] = m_max; partial_l[ps_idx] = l_sum; }
        partial_acc[(ps_idx * 2u + 0u) * 32u + lane] = acc0;
        partial_acc[(ps_idx * 2u + 1u) * 32u + lane] = acc1;
    }
}

kernel void fp16_splitk_stage2_combine(
    const device float*  partial_m    [[buffer(0)]],
    const device float*  partial_l    [[buffer(1)]],
    const device float4* partial_acc  [[buffer(2)]],
    device float4*       out_f4       [[buffer(3)]],
    constant AttnParams& p            [[buffer(4)]],
    uint lane [[thread_position_in_threadgroup]],
    uint hq   [[threadgroup_position_in_grid]]
) {
    if (hq >= p.n_q_heads) return;
    const size_t base_ps = size_t(hq) * p.n_splits;

    float m_global = -INFINITY;
    for (uint s = lane; s < p.n_splits; s += 32u) {
        m_global = max(m_global, partial_m[base_ps + s]);
    }
    m_global = simd_max(m_global);

    float l_global = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    for (uint s = 0u; s < p.n_splits; ++s) {
        const float ls = partial_l[base_ps + s];
        if (ls > 0.0f) {
            const float w = exp2(partial_m[base_ps + s] - m_global);
            l_global = fma(ls, w, l_global);
            const size_t ps_idx = base_ps + s;
            acc0 = fma(partial_acc[(ps_idx * 2u + 0u) * 32u + lane], w, acc0);
            acc1 = fma(partial_acc[(ps_idx * 2u + 1u) * 32u + lane], w, acc1);
        }
    }
    const float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;
    out_f4[(size_t(hq) * 2u + 0u) * 32u + lane] = acc0 * inv_l;
    out_f4[(size_t(hq) * 2u + 1u) * 32u + lane] = acc1 * inv_l;
}
