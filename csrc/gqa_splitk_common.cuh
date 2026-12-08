// gqa_splitk_common.cuh - shared GQA-grouped split-K decode attention machinery (cloud-qi2-tqt-kv-r2).
//
// Both kernels include this header, so the TQT-KV kernel and the FP16/BF16 baseline run the SAME
// launch geometry, tile loop, online softmax, CTA merge, workspace layout and split heuristic.
// Only the per-token decode (codec) and the stage-2 epilogue differ.
//
// Geometry (decode, one query token per sequence, head_dim = 256):
//   stage 1 grid = (n_kv_heads * G / GQ, num_splits), block = kWarpsPerCta warps.
//     One CTA = one KV head, GQ query heads of its group (GQ = largest power of 2 <= 8 dividing G),
//     one contiguous token range [split * chunk, min(T, (split + 1) * chunk)).
//     Each warp walks tiles of NT = 32 / GQ tokens (warp w takes tiles w, w + kWarpsPerCta, ...).
//     Each lane owns 8 of the 256 dims, so every K/V token is decoded ONCE per CTA and shared
//     by all GQ query heads.
//   stage 2 grid = (n_q_heads), block = 1 warp: exact log-sum-exp merge of the num_splits partials.
//
// Workspace (float32, written by stage 1, read by stage 2; no decompressed K/V anywhere):
//   part_acc [n_q_heads][S][256]  element e = j * 32 + lane  (lane's j-th owned dim, unnormalised)
//   part_ml  [n_q_heads][S][2]    (m, l) = running max logit and sum of exp(logit - m)
//   part_lat [n_q_heads][S][32]   optional V-side LSA latent accumulator (lane r = latent r)
#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cmath>

namespace gqa_splitk {

constexpr int kHeadDim = 256;
constexpr int kDimsPerLane = 8;          // 256 dims / 32 lanes
constexpr int kWarpsPerCta = 4;          // 128 threads per stage-1 CTA
constexpr int kMaxGroup = 8;             // query heads per CTA (Qwen4 16Q:2KV -> G = 8)
constexpr int kMinTilesPerWarp = 4;      // a split gives every warp >= 4 tiles
constexpr int kCtasPerSmTarget = 2;      // auto split: aim at 2 resident CTAs per SM
constexpr int kMaxSplits = 1024;
constexpr int kMaxLsaRank = 32;
constexpr int kPartFloats = kHeadDim;    // per (q head, split) accumulator floats
constexpr int kLatFloats = kMaxLsaRank;  // per (q head, split) latent floats
constexpr unsigned kFullMask = 0xFFFFFFFFu;

__host__ __device__ constexpr int tile_tokens(int gq) { return 32 / gq; }

__host__ __device__ inline int ceil_div_i(int a, int b) { return (a + b - 1) / b; }

// Largest power of two <= kMaxGroup that divides G (G = n_q_heads / n_kv_heads).
__host__ __device__ inline int group_size_for(int g) {
    int gq = kMaxGroup;
    while (gq > 1 && (g % gq) != 0) gq >>= 1;
    return gq;
}

// Auto split count. Returns the REQUESTED count; split_layout() turns it into non-empty splits.
//   ctas_per_split = n_kv_heads * G / GQ
//   want = ceil(kCtasPerSmTarget * num_sms / ctas_per_split)      (fill the GPU)
//   cap  = max(1, T / (kWarpsPerCta * NT * kMinTilesPerWarp))     (keep >= 4 tiles per warp)
inline int select_num_splits(int n_q_heads, int n_kv_heads, int T, int num_sms) {
    if (n_q_heads <= 0 || n_kv_heads <= 0 || T <= 0 || num_sms <= 0) return 1;
    const int g = n_q_heads / n_kv_heads;
    const int gq = group_size_for(g);
    const int ctas_per_split = n_kv_heads * (g / gq);
    const int min_tokens = kWarpsPerCta * tile_tokens(gq) * kMinTilesPerWarp;
    const int want = ceil_div_i(kCtasPerSmTarget * num_sms, ctas_per_split);
    int cap = T / min_tokens;
    if (cap < 1) cap = 1;
    int s = want < cap ? want : cap;
    if (s < 1) s = 1;
    if (s > kMaxSplits) s = kMaxSplits;
    return s;
}

// chunk = ceil(T / s) rounded up to a whole tile; effective splits = ceil(T / chunk), all non-empty.
inline void split_layout(int T, int s_req, int gq, int* chunk_out, int* splits_out) {
    const int nt = tile_tokens(gq);
    int s = s_req < 1 ? 1 : (s_req > kMaxSplits ? kMaxSplits : s_req);
    int chunk = ceil_div_i(T, s);
    chunk = ceil_div_i(chunk, nt) * nt;
    *chunk_out = chunk;
    *splits_out = ceil_div_i(T, chunk);
}

inline size_t workspace_bytes(int n_q_heads, int num_splits, bool with_lat) {
    const size_t per = (size_t)kPartFloats + 2u + (with_lat ? (size_t)kLatFloats : 0u);
    return (size_t)n_q_heads * (size_t)num_splits * per * sizeof(float);
}

struct Workspace {
    float* acc;  // [n_q][S][256]
    float* ml;   // [n_q][S][2]
    float* lat;  // [n_q][S][32] or nullptr
};

inline Workspace carve_workspace(void* base, int n_q_heads, int num_splits, bool with_lat) {
    float* f = static_cast<float*>(base);
    Workspace w;
    w.acc = f;
    w.ml = f + (size_t)n_q_heads * num_splits * kPartFloats;
    w.lat = with_lat ? (w.ml + (size_t)n_q_heads * num_splits * 2u) : nullptr;
    return w;
}

struct SplitArgs {
    int T;
    int G;            // query heads per KV head
    int chunk;        // tokens per split (multiple of NT)
    int num_splits;   // effective splits (grid.y)
    float softmax_scale;
};

// ---------------------------------------------------------------------------------------------
// Transposed warp reduction. Input: every lane holds N partial values (N a power of 2 <= 32).
// Output: v[0] of lane L holds the warp-wide sum of value index (L >> (5 - log2 N)).
// For N = 32 that is index L, using 31 shuffles for 32 dot products (a plain per-value
// butterfly needs 32 x 5 = 160).
// ---------------------------------------------------------------------------------------------
template <int M, int N, int O>
struct TransposeReduce {
    __device__ static __forceinline__ void run(float (&v)[M], int lane) {
        if constexpr (O == 0) {
            (void)v;
            (void)lane;
        } else if constexpr (N > 1) {
            constexpr int H = N / 2;
            const bool upper = (lane & O) != 0;
#pragma unroll
            for (int i = 0; i < H; ++i) {
                const float send = upper ? v[i] : v[i + H];
                const float keep = upper ? v[i + H] : v[i];
                v[i] = keep + __shfl_xor_sync(kFullMask, send, O);
            }
            TransposeReduce<M, H, O / 2>::run(v, lane);
        } else {
            v[0] += __shfl_xor_sync(kFullMask, v[0], O);
            TransposeReduce<M, 1, O / 2>::run(v, lane);
        }
    }
};

template <int M>
__device__ __forceinline__ void transpose_reduce(float (&v)[M], int lane) {
    static_assert(M >= 1 && M <= 32 && (M & (M - 1)) == 0, "M must be a power of two <= 32");
    TransposeReduce<M, M, 16>::run(v, lane);
}

// Max / sum over the NT lanes of one head group (lanes g*NT .. g*NT+NT-1).
template <int NT>
__device__ __forceinline__ float group_max(float x) {
#pragma unroll
    for (int o = NT / 2; o >= 1; o >>= 1) x = fmaxf(x, __shfl_xor_sync(kFullMask, x, o));
    return x;
}

template <int NT>
__device__ __forceinline__ float group_sum(float x) {
#pragma unroll
    for (int o = NT / 2; o >= 1; o >>= 1) x += __shfl_xor_sync(kFullMask, x, o);
    return x;
}

// ---------------------------------------------------------------------------------------------
// Stage 1: GQA-grouped split-K kernel body, generic over the codec.
//
// Codec interface (all static __device__):
//   typename Codec::Params
//   void load_q(const Params&, int hq, int lane, float (&q)[8])          lane-layout query
//   void decode_k(const Params&, int hkv, int t, int lane, float (&k)[8]) scaled key, lane layout
//   void decode_v(const Params&, int hkv, int t, int lane, float (&v)[8]) scaled value, lane layout
//   float bias(const Params&, int hq, int t)                              additive logit bias
//   bool has_lat(const Params&)                                           V-side latent path on?
//   float v_latent(const Params&, int hkv, int t, int lane)               latent `lane` of page(t)
// ---------------------------------------------------------------------------------------------
template <class Codec, int GQ>
__global__ void __launch_bounds__(32 * kWarpsPerCta)
splitk_stage1_kernel(const typename Codec::Params p, const SplitArgs a, const Workspace ws) {
    static_assert(GQ >= 1 && GQ <= kMaxGroup && (GQ & (GQ - 1)) == 0, "GQ must be 1, 2, 4 or 8");
    constexpr int NT = 32 / GQ;   // tokens per warp tile; GQ * NT == 32 dot products per tile

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int grp = blockIdx.x;                 // query-head group index
    const int split = blockIdx.y;
    const int hq0 = grp * GQ;                   // first query head of the group
    const int hkv = hq0 / a.G;                  // its KV head
    const int t_begin = split * a.chunk;
    const int t_end = min(a.T, t_begin + a.chunk);
    const bool lat_on = Codec::has_lat(p);

    // Lane ownership for the softmax: lane = g_own * NT + t_own.
    const int g_own = lane / NT;
    const int t_own = lane % NT;

    float q[GQ][kDimsPerLane];
#pragma unroll
    for (int g = 0; g < GQ; ++g) Codec::load_q(p, hq0 + g, lane, q[g]);

    float acc[GQ][kDimsPerLane];
    float lat[GQ];
#pragma unroll
    for (int g = 0; g < GQ; ++g) {
        lat[g] = 0.0f;
#pragma unroll
        for (int j = 0; j < kDimsPerLane; ++j) acc[g][j] = 0.0f;
    }
    float my_m = -INFINITY;   // running max for head g_own (replicated over its NT lanes)
    float my_l = 0.0f;        // running sum of exp(logit - my_m)

    __shared__ float s_p[kWarpsPerCta][32];
    __shared__ float s_alpha[kWarpsPerCta][GQ];

    for (int tile0 = t_begin + warp * NT; tile0 < t_end; tile0 += kWarpsPerCta * NT) {
        // ---- K: decode each token once, dot it with all GQ query heads ----
        float dots[GQ * NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int tok = min(tile0 + t, t_end - 1);   // clamp the load; masked below
            float k8[kDimsPerLane];
            Codec::decode_k(p, hkv, tok, lane, k8);
#pragma unroll
            for (int g = 0; g < GQ; ++g) {
                float d = 0.0f;
#pragma unroll
                for (int j = 0; j < kDimsPerLane; ++j) d = fmaf(q[g][j], k8[j], d);
                dots[g * NT + t] = d;
            }
        }
        transpose_reduce<GQ * NT>(dots, lane);   // lane L now holds dot index L = g_own*NT + t_own

        // ---- online softmax, one rescale per tile ----
        const int tok_own = tile0 + t_own;
        float x = -INFINITY;
        if (tok_own < t_end) {
            x = (dots[0] + Codec::bias(p, hq0 + g_own, tok_own)) * a.softmax_scale;
        }
        const float tmax = group_max<NT>(x);             // finite: token tile0 is always valid
        const float m_new = fmaxf(my_m, tmax);
        const float alpha = expf(my_m - m_new);          // 0 on the first tile (my_m = -inf)
        const float pv = expf(x - m_new);                // 0 for masked tokens
        const float psum = group_sum<NT>(pv);
        my_l = fmaf(my_l, alpha, psum);
        my_m = m_new;
        s_p[warp][lane] = pv;
        if (t_own == 0) s_alpha[warp][g_own] = alpha;
        __syncwarp();

        // ---- V: decode each token once, accumulate into all GQ heads (rotated / plain domain) ----
#pragma unroll
        for (int g = 0; g < GQ; ++g) {
            const float ag = s_alpha[warp][g];
            lat[g] *= ag;
#pragma unroll
            for (int j = 0; j < kDimsPerLane; ++j) acc[g][j] *= ag;
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int tok = tile0 + t;
            if (tok >= t_end) break;                     // warp-uniform
            float v8[kDimsPerLane];
            Codec::decode_v(p, hkv, tok, lane, v8);
            const float cl = lat_on ? Codec::v_latent(p, hkv, tok, lane) : 0.0f;
#pragma unroll
            for (int g = 0; g < GQ; ++g) {
                const float pg = s_p[warp][g * NT + t];
                lat[g] = fmaf(pg, cl, lat[g]);
#pragma unroll
                for (int j = 0; j < kDimsPerLane; ++j) acc[g][j] = fmaf(pg, v8[j], acc[g][j]);
            }
        }
        __syncwarp();
    }

    // ---- merge the kWarpsPerCta warp states into one partial per query head ----
    __shared__ float s_m[kWarpsPerCta][GQ];
    __shared__ float s_l[kWarpsPerCta][GQ];
    __shared__ float s_acc[kWarpsPerCta][GQ][kHeadDim];   // 32 KiB at GQ = 8
    __shared__ float s_lat[kWarpsPerCta][GQ][kMaxLsaRank];
    if (t_own == 0) {
        s_m[warp][g_own] = my_m;
        s_l[warp][g_own] = my_l;
    }
    __syncthreads();
#pragma unroll
    for (int g = 0; g < GQ; ++g) {
        float mg = -INFINITY;
#pragma unroll
        for (int w = 0; w < kWarpsPerCta; ++w) mg = fmaxf(mg, s_m[w][g]);
        const float sc = (mg == -INFINITY) ? 0.0f : expf(s_m[warp][g] - mg);
#pragma unroll
        for (int j = 0; j < kDimsPerLane; ++j) s_acc[warp][g][j * 32 + lane] = acc[g][j] * sc;
        s_lat[warp][g][lane] = lat[g] * sc;
    }
    __syncthreads();

    const int S = a.num_splits;
    for (int idx = threadIdx.x; idx < GQ * kHeadDim; idx += 32 * kWarpsPerCta) {
        const int g = idx / kHeadDim;
        const int e = idx % kHeadDim;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarpsPerCta; ++w) s += s_acc[w][g][e];
        ws.acc[((size_t)(hq0 + g) * S + split) * kPartFloats + e] = s;
    }
    if (lat_on) {
        for (int idx = threadIdx.x; idx < GQ * kMaxLsaRank; idx += 32 * kWarpsPerCta) {
            const int g = idx / kMaxLsaRank;
            const int r = idx % kMaxLsaRank;
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarpsPerCta; ++w) s += s_lat[w][g][r];
            ws.lat[((size_t)(hq0 + g) * S + split) * kLatFloats + r] = s;
        }
    }
    if (threadIdx.x < GQ) {
        const int g = threadIdx.x;
        float mg = -INFINITY;
#pragma unroll
        for (int w = 0; w < kWarpsPerCta; ++w) mg = fmaxf(mg, s_m[w][g]);
        float lg = 0.0f;
        if (mg != -INFINITY) {
#pragma unroll
            for (int w = 0; w < kWarpsPerCta; ++w) lg = fmaf(expf(s_m[w][g] - mg), s_l[w][g], lg);
        }
        ws.ml[((size_t)(hq0 + g) * S + split) * 2 + 0] = mg;
        ws.ml[((size_t)(hq0 + g) * S + split) * 2 + 1] = lg;
    }
}

// ---------------------------------------------------------------------------------------------
// Stage 2 helper: exact log-sum-exp merge of the S partials of one query head (one warp).
// Returns the merged, UNNORMALISED lane accumulators (acc[j] = workspace element j*32+lane),
// the merged latent (lane r), and the merged denominator L.
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ void merge_partials(const Workspace& ws, int hq, int S, int lane,
                                               bool lat_on, float (&acc)[kDimsPerLane],
                                               float& lat, float& L) {
    float M = -INFINITY;
    for (int s = lane; s < S; s += 32) M = fmaxf(M, ws.ml[((size_t)hq * S + s) * 2 + 0]);
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) M = fmaxf(M, __shfl_xor_sync(kFullMask, M, o));

#pragma unroll
    for (int j = 0; j < kDimsPerLane; ++j) acc[j] = 0.0f;
    lat = 0.0f;
    L = 0.0f;
    if (M == -INFINITY) return;
    for (int s = 0; s < S; ++s) {
        const size_t base = (size_t)hq * S + s;
        const float ms = ws.ml[base * 2 + 0];
        const float ls = ws.ml[base * 2 + 1];
        const float w = expf(ms - M);                 // 0 for an empty partial (ms = -inf)
        L = fmaf(w, ls, L);
        const float* pa = ws.acc + base * kPartFloats;
#pragma unroll
        for (int j = 0; j < kDimsPerLane; ++j) acc[j] = fmaf(w, pa[j * 32 + lane], acc[j]);
        if (lat_on) lat = fmaf(w, ws.lat[base * kLatFloats + lane], lat);
    }
}

}  // namespace gqa_splitk
