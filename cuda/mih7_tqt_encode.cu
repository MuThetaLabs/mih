// mih7_tqt_encode.cu - Candidate D Blackwell (sm_120) CUDA encoder/decoder for MIH7 v3 (k=1..8).
//
// Supports:
//   - Independent routed role widths k in 1..8 (including k=1 and k=8 C2 circular 1024-state trellis)
//   - Optional H16 block-orthogonal output rotation (normalized FWHT-16 on 16-row blocks)
//   - Optional H128 signed input rotation bypass (rot_h128 in {0, 1})
//   - 3-scale candidate search (n_cand in {1, 3}) + optional 1-sweep activation-weighted GSQ
//   - Strict positive finite binary16 scales (0 < h <= 0x7BFF); sticky 0x7E00 marker on rejected non-finite input
//   - Zero __constant__ tables, zero spills on sm_120 (recompute-on-the-fly cache policy for k=7..8)
#include "gpu_guard.hpp"
#include "tqt_sub4_enc_core.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace m7 {

using sub4enc::d2f;
using sub4enc::d2h_rne;
using sub4enc::d2u;
using sub4enc::d_add;
using sub4enc::d_div;
using sub4enc::d_mul;
using sub4enc::d_sqrt;
using sub4enc::d_sub;
using sub4enc::fadd;
using sub4enc::finf;
using sub4enc::fmin_scan;
using sub4enc::fmul;
using sub4enc::fsub;
using sub4enc::h2d;
using sub4enc::h2f;
using sub4enc::kBlock;
using sub4enc::kPadN;
using sub4enc::kStates;
using sub4enc::kSteps;
using sub4enc::kThreads;
using sub4enc::pad;
using sub4enc::sign_neg;

constexpr unsigned kFull = 0xFFFFFFFFu;

template <int K>
struct Rate {
    static_assert(K >= 1 && K <= 8, "MIH7 routed role width K in 1..8");
    static constexpr int L = 10 + K;
    static constexpr int NU = 1 << K;
    static constexpr int HSH = 10 - K;
    static constexpr int LOWM = (1 << HSH) - 1;
    static constexpr uint32_t words_per_block = 2u * (uint32_t) K;
    static constexpr uint32_t bytes_per_block = 8u * (uint32_t) K;
    static constexpr uint32_t hmul = 0x9E3779B1u << (32 - L);
    static constexpr uint32_t hadd = 0x7F4A7C15u << (32 - L);

    SUB4_HD static int g_of(int tid) { return tid >> K; }
    SUB4_HD static int h_of(int tid) { return tid & (NU - 1); }
    SUB4_HD static int state_of(int tid) { return (h_of(tid) << HSH) | g_of(tid); }
    SUB4_HD static int tid_of(int s) { return ((s & LOWM) << K) | (s >> HSH); }
    SUB4_HD static int prev_base(int tid) { return g_of(tid) << K; }
};

SUB4_HD uint32_t c2_pair_x(uint32_t x) {
    const uint32_t y = sub4::rotl16(x);
    const uint32_t z = y * 0x2C1B3C6Du + 0x9E3779B9u;
    const uint32_t z2 = z * 0x297A2D39u + 0x7F4A7C15u;
    return sub4::hadd2((z & 0x8FFF8FFFu) ^ 0x3B603B60u, (z2 & 0x8FFF8FFFu) ^ 0x3B603B60u);
}

template <int K>
SUB4_HD void window_values(uint32_t v, float& a, float& b) {
    const uint32_t x = v * Rate<K>::hmul + Rate<K>::hadd;
    const uint32_t p = c2_pair_x(x);
    a = h2f(p);
    b = h2f(p >> 16);
}

template <int K>
SUB4_HD uint32_t x0_of_state(int ns) {
    return ((uint32_t) ns << K) * Rate<K>::hmul + Rate<K>::hadd;
}

template <int N>
struct Arr {
    static constexpr int n = N > 0 ? N : 1;
};

SUB4_HD constexpr int cfg_nf(int k) {
    return k == 1 ? 2 : (k == 2 ? 4 : (k == 3 ? 8 : (k == 4 ? 16 : (k == 5 ? 4 : 0))));
}
SUB4_HD constexpr int cfg_nh(int k) {
    return k == 5 ? 16 : (k == 6 ? 20 : 0);
}

template <int K, int NF, int NH>
struct WinCache {
    float c0[Arr<NF>::n], c1[Arr<NF>::n];
    uint32_t ch[Arr<NH>::n];
    uint32_t x0;
    SUB4_HD void init(int ns) {
        x0 = x0_of_state<K>(ns);
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int u = 0; u < NF; ++u) {
            const uint32_t p = c2_pair_x(x0 + (uint32_t) u * Rate<K>::hmul);
            c0[u] = h2f(p);
            c1[u] = h2f(p >> 16);
        }
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int j = 0; j < NH; ++j) {
            ch[j] = c2_pair_x(x0 + (uint32_t) (NF + j) * Rate<K>::hmul);
        }
    }
    SUB4_HD void fence(uint32_t z) {
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int j = 0; j < NH; ++j) ch[j] ^= z;
        x0 ^= z;
    }
};

template <int K, int NF, int NH, bool BP>
SUB4_HD void acs(const float* old, const WinCache<K, NF, NH>& wc, float t0, float t1, float& best_out, int& arg_out) {
    constexpr int NU = 1 << K;
    float best = finf();
    int arg = 0;
#if defined(__CUDA_ARCH__)
#pragma unroll 4
#endif
    for (int u = 0; u < NU; ++u) {
        float v0, v1;
        if (u < NF) {
            v0 = wc.c0[u < NF ? u : 0];
            v1 = wc.c1[u < NF ? u : 0];
        } else if (u < NF + NH) {
            const uint32_t p = wc.ch[(u >= NF && u < NF + NH) ? u - NF : 0];
            v0 = h2f(p);
            v1 = h2f(p >> 16);
        } else {
            const uint32_t p = c2_pair_x(wc.x0 + (uint32_t) u * Rate<K>::hmul);
            v0 = h2f(p);
            v1 = h2f(p >> 16);
        }
        const float d0 = fsub(v0, t0), d1 = fsub(v1, t1);
        const float cost = fadd(fadd(old[u + (u >> 5)], fmul(d0, d0)), fmul(d1, d1));
        if constexpr (BP) {
            if (cost < best) {
                best = cost;
                arg = u;
            }
        } else {
            best = fmin_scan(best, cost);
        }
    }
    best_out = best;
    arg_out = arg;
}

template <int K>
SUB4_HD void traceback(const uint32_t* bp, int start, uint32_t* Bw) {
    int s = start;
    for (int p = kSteps - 1; p >= 0; --p) {
        const int t = Rate<K>::tid_of(s), warp = t >> 5, lane = t & 31;
        int u = 0;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int j = 0; j < K; ++j) u |= (int) ((bp[(p * K + j) * 32 + warp] >> lane) & 1u) << j;
        const int o = K * p, q = o >> 5, sh = o & 31;
        Bw[q] |= (uint32_t) u << sh;
        if (sh + K > 32) Bw[q + 1] |= (uint32_t) u >> (32 - sh);
        s = u | ((s & Rate<K>::LOWM) << K);
    }
}

template <int K>
inline double code_rms_c2() {
    constexpr uint32_t n = 1u << Rate<K>::L;
    double ss = 0.0;
    for (uint32_t w = 0; w < n; ++w) {
        float a, b;
        window_values<K>(w, a, b);
        ss += (double) a * a + (double) b * b;
    }
    return std::sqrt(ss / (2.0 * n));
}

template <int K>
SUB4_HD uint32_t lane_bits(const uint32_t* W, int lane) {
    const uint32_t b0 = 2u * (uint32_t) lane * (uint32_t) K;
    const uint32_t q = b0 >> 5;
    const uint32_t q1 = (q + 1u == Rate<K>::words_per_block) ? 0u : q + 1u;
    return sub4::funnel_r(W[q], W[q1], b0 & 31u);
}

SUB4_HD uint16_t clamp_pos_f16(uint16_t h) {
    const uint16_t m = h & 0x7FFFu;
    if (m == 0) return 1u;
    if (m > 0x7BFFu) return 0x7BFFu;
    return m;  // strictly positive finite
}

// ------------------------------------------------------------------------------------------ H16 transform
__global__ void h16_transform_kernel(const float* __restrict__ in, float* __restrict__ out,
                                     int64_t n_groups, int64_t cols) {
    const int64_t gid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n_groups * cols) return;
    const int64_t grp = gid / cols;
    const int64_t col = gid - grp * cols;
    const int64_t base_row = grp * 16;
    float v[16];
#pragma unroll
    for (int r = 0; r < 16; ++r) v[r] = in[(base_row + r) * cols + col];
#pragma unroll
    for (int step = 1; step < 16; step <<= 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int j = i + (i & -step);
            const float a = v[j], b = v[j + step];
            v[j] = a + b;
            v[j + step] = a - b;
        }
    }
#pragma unroll
    for (int r = 0; r < 16; ++r) out[(base_row + r) * cols + col] = v[r] * 0.25f;
}

// ------------------------------------------------------------------------------------------ Viterbi encoder
template <int K, int NF, int NH, bool BP>
__device__ __forceinline__ void run_pass(int lane, int warp, int ns, int pb, float (*cost)[kPadN],
                                         const float* tgt, uint32_t* bp, const uint32_t* zero, float& best) {
    WinCache<K, NF, NH> wc;
    wc.init(ns);
    int arg = 0;
#pragma unroll 1
    for (int p = 0; p < kSteps; ++p) {
        const float2 t = reinterpret_cast<const float2*>(tgt)[p];
        wc.fence(*(const volatile uint32_t*) zero);
        acs<K, NF, NH, BP>(cost[p & 1] + pad(pb), wc, t.x, t.y, best, arg);
        cost[(p & 1) ^ 1][pad(ns)] = best;
        if constexpr (BP) {
            uint32_t mine = 0;
#pragma unroll
            for (int j = 0; j < K; ++j) {
                const uint32_t b = __ballot_sync(kFull, (arg >> j) & 1);
                if (lane == j) mine = b;
            }
            if (lane < K) bp[(p * K + lane) * 32 + warp] = mine;
        }
        __syncthreads();
    }
}

template <int K>
__global__ void __launch_bounds__(kThreads, 1)
    mih7_viterbi_kernel(const float* __restrict__ W, int64_t blk0, double code_rms, int n_cand, int rot_h128,
                        uint8_t* __restrict__ codes, uint16_t* __restrict__ scales, int64_t pitch) {
    constexpr int NF = cfg_nf(K), NH = cfg_nh(K);
    extern __shared__ uint32_t bp[];  // [64][K][32]
    __shared__ float cost[2][kPadN];
    __shared__ __align__(16) float s_t[kBlock];
    __shared__ double s_r[kBlock];
    __shared__ double s_q[kBlock];
    __shared__ float red_v[32];
    __shared__ int red_i[32];
    __shared__ uint32_t s_B[2 * K];
    __shared__ double s_base;
    __shared__ uint16_t s_sh;
    __shared__ int s_start;
    __shared__ uint32_t s_zero;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ns = Rate<K>::state_of(tid), pb = Rate<K>::prev_base(tid);
    const int nc = n_cand < 1 ? 1 : (n_cand > 3 ? 3 : n_cand);
    const float inf = finf();
    const int64_t blk = blk0 + (int64_t) blockIdx.x;

    if (tid == 0) s_zero = 0u;
    if (tid < kBlock) {
        const float x = W[blk * kBlock + tid];
        s_r[tid] = (rot_h128 && sign_neg(tid)) ? -(double) x : (double) x;
    }
    __syncthreads();
    if (rot_h128) {
#pragma unroll 1
        for (int len = 1; len < kBlock; len <<= 1) {
            if (tid < kBlock / 2) {
                const int k = (tid / len) * 2 * len + (tid % len);
                const double a = s_r[k], b = s_r[k + len];
                s_r[k] = d_add(a, b);
                s_r[k + len] = d_sub(a, b);
            }
            __syncthreads();
        }
        if (tid < kBlock) s_r[tid] = d_div(s_r[tid], d_sqrt(128.0));
        __syncthreads();
    }
    if (tid < kBlock) s_q[tid] = d_mul(s_r[tid], s_r[tid]);
    __syncthreads();
    if (tid == 0) {
        double ss = 0.0;
        for (int i = 0; i < kBlock; ++i) ss = d_add(ss, s_q[i]);
        s_base = d_div(d_sqrt(d_div(ss, (double) kBlock)), code_rms);
    }
    __syncthreads();

#pragma unroll 1
    for (int ci = 0; ci < nc; ++ci) {
        if (tid == 0) {
            const uint16_t raw = sub4enc::scale_candidate(s_base, ci);
            s_sh = clamp_pos_f16(raw);
        }
        if (tid < 2 * K) s_B[tid] = 0u;
        __syncthreads();
        if (tid < kBlock) s_t[tid] = d2f(d_div(s_r[tid], h2d(s_sh)));
        cost[0][pad(ns)] = 0.0f;
        __syncthreads();
        float best;
        run_pass<K, NF, NH, false>(lane, warp, ns, pb, cost, s_t, bp, &s_zero, best);
        float v = best;
        int i = ns;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float v2 = __shfl_xor_sync(kFull, v, off);
            const int i2 = __shfl_xor_sync(kFull, i, off);
            if (sub4enc::amin_better(v2, i2, v, i)) { v = v2; i = i2; }
        }
        if (lane == 0) { red_v[warp] = v; red_i[warp] = i; }
        __syncthreads();
        if (warp == 0) {
            v = red_v[lane];
            i = red_i[lane];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float v2 = __shfl_xor_sync(kFull, v, off);
                const int i2 = __shfl_xor_sync(kFull, i, off);
                if (sub4enc::amin_better(v2, i2, v, i)) { v = v2; i = i2; }
            }
            if (lane == 0) s_start = i;
        }
        __syncthreads();
        const int start = s_start;
        cost[0][pad(ns)] = (ns == start) ? 0.0f : inf;
        __syncthreads();
        run_pass<K, NF, NH, true>(lane, warp, ns, pb, cost, s_t, bp, &s_zero, best);
        if (tid == 0) traceback<K>(bp, start, s_B);
        __syncthreads();
        const int64_t dst = blk + (int64_t) ci * pitch;
        if (tid < 2 * K) reinterpret_cast<uint32_t*>(codes)[dst * (2 * K) + tid] = s_B[tid];
        if (tid == 0) scales[dst] = s_sh;
        __syncthreads();
    }
}

// ------------------------------------------------------------------------------------------ GSQ / Candidate Select (k=1..8)
struct GsqState {
    double y[128], u[128], grad[128], tmp[256], den[128], delta[24];
    unsigned win[64], saved[64], choice[256];
    double best;
    uint16_t scale, saved_scale;
    int bad;
};

SUB4_HD bool finite64(double x) {
    return ((d2u(x) >> 52) & 2047u) != 2047u;
}

__device__ void gsq_sum(GsqState& s, bool two) {
    __syncthreads();
    for (int step = 64; step; step >>= 1) {
        if ((int) threadIdx.x < step) {
            const int i = (int) threadIdx.x;
            s.tmp[i] = d_add(s.tmp[i], s.tmp[i + step]);
            if (two) s.den[i] = d_add(s.den[i], s.den[i + step]);
        }
        __syncthreads();
    }
}

__device__ void gsq_score(GsqState& s, const float* a) {
    const int tid = (int) threadIdx.x;
    s.den[tid] = d_mul(h2d(s.scale), s.u[tid]) - s.y[tid];
    __syncthreads();
    double g = 0.0;
    for (int j = 0; j < 128; ++j) g = d_add(g, d_mul(s.den[j], (double) a[128 * j + tid]));
    s.grad[tid] = g;
    s.tmp[tid] = d_mul(g, s.den[tid]);
    gsq_sum(s, false);
    const bool take = s.tmp[0] < s.best;
    if (take && tid < 64) s.saved[tid] = s.win[tid];
    __syncthreads();
    if (tid == 0) {
        if (!finite64(s.tmp[0])) s.bad = 1;
        if (take) { s.best = s.tmp[0]; s.saved_scale = s.scale; }
    }
    __syncthreads();
}

template <int K>
__device__ void gsq_decode(GsqState& s, bool restore) {
    const int tid = (int) threadIdx.x;
    if (tid < 64) {
        if (restore) s.win[tid] = s.saved[tid];
        float x, y;
        window_values<K>(s.win[tid], x, y);
        s.u[2 * tid] = (double) x;
        s.u[2 * tid + 1] = (double) y;
    }
    if (restore && tid == 0) s.scale = s.saved_scale;
    __syncthreads();
}

__device__ void gsq_refit(GsqState& s, const float* a) {
    const int tid = (int) threadIdx.x;
    double q = 0.0;
    for (int j = 0; j < 128; ++j) q = d_add(q, d_mul(s.u[j], (double) a[128 * j + tid]));
    s.tmp[tid] = d_mul(q, s.y[tid]);
    s.den[tid] = d_mul(q, s.u[tid]);
    gsq_sum(s, true);
    if (tid == 0 && s.den[0] > 0.0) {
        const double f = s.tmp[0] / s.den[0];
        if (finite64(f) && f > 0.0) {
            const uint16_t v = d2h_rne(f < 0x1p-24 ? 0x1p-24 : (f > 65504.0 ? 65504.0 : f));
            if (v > 0 && v <= 0x7BFFu) s.scale = v;
        }
    }
    __syncthreads();
}

template <int K>
SUB4_HD unsigned gsq_changed(const GsqState& s, int p, int back, unsigned mask) {
    return (s.win[(p - back) & 63] ^ (mask << (back * K))) & ((1u << (10 + K)) - 1u);
}

SUB4_HD int gsq_coord(int p, int i) { return 2 * ((p - (i >> 1)) & 63) + (i & 1); }

template <int K>
__device__ void gsq_sweep(GsqState& s, const float* a) {
    constexpr int J = 1 + (10 + K - 1) / K;
    constexpr int N = 2 * J;
    constexpr int M = 1 << K;
    const int tid = (int) threadIdx.x;
    const double sc = h2d(s.scale);
#pragma unroll 1
    for (int p = 0; p < 64; ++p) {
        for (int m = tid; m < M; m += 128) {
            double d[N];
#pragma unroll
            for (int b = 0; b < J; ++b) {
                float x, y;
                window_values<K>(gsq_changed<K>(s, p, b, (unsigned) m), x, y);
                const int t = gsq_coord(p, 2 * b);
                d[2 * b] = d_mul(sc, (double) x - s.u[t]);
                d[2 * b + 1] = d_mul(sc, (double) y - s.u[t + 1]);
            }
            double cost = 0.0;
#pragma unroll
            for (int i = 0; i < N; ++i) {
                const int t = gsq_coord(p, i);
                double g = 0.0;
#pragma unroll
                for (int j = 0; j < N; ++j) g = d_add(g, d_mul(d[j], (double) a[128 * gsq_coord(p, j) + t]));
                cost = d_add(cost, d_mul(d[i], d_add(2.0 * s.grad[t], g)));
            }
            s.tmp[m] = cost;
            s.choice[m] = (unsigned) m;
        }
        __syncthreads();
        for (int width = M; width > 1; width >>= 1) {
            for (int t = tid; t < width / 2; t += 128) {
                const int j = t + width / 2;
                if (s.tmp[j] < s.tmp[t] || (s.tmp[j] == s.tmp[t] && s.choice[j] < s.choice[t])) {
                    s.tmp[t] = s.tmp[j];
                    s.choice[t] = s.choice[j];
                }
            }
            __syncthreads();
        }
        const unsigned best = s.choice[0];
        if (best) {
            if (tid < J) {
                float x, y;
                const int t = gsq_coord(p, 2 * tid);
                const unsigned win = gsq_changed<K>(s, p, tid, best);
                window_values<K>(win, x, y);
                s.delta[2 * tid] = d_mul(sc, (double) x - s.u[t]);
                s.delta[2 * tid + 1] = d_mul(sc, (double) y - s.u[t + 1]);
                s.win[t / 2] = win;
                s.u[t] = (double) x;
                s.u[t + 1] = (double) y;
            }
            __syncthreads();
            double g = s.grad[tid];
#pragma unroll
            for (int j = 0; j < N; ++j) g = d_add(g, d_mul(s.delta[j], (double) a[128 * gsq_coord(p, j) + tid]));
            s.grad[tid] = g;
        }
        __syncthreads();
    }
}

template <int K>
__global__ void __launch_bounds__(128, 1)
    mih7_gsq_kernel(const float* __restrict__ W, const float* __restrict__ metric, int metric_blocks,
                    const uint32_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                    int64_t pitch, int nc, int rot_h128, int do_gsq,
                    uint32_t* __restrict__ out, uint16_t* __restrict__ out_scales) {
    __shared__ GsqState s;
    const int64_t i = (int64_t) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int64_t m_idx = (metric_blocks <= 1) ? 0 : (i % (int64_t) metric_blocks);
    const float* a = metric + m_idx * 16384;

    if (tid == 0) {
        s.best = 1e300;
        s.saved_scale = 0;
        s.bad = 0;
        for (int c = 0; c < nc; ++c) {
            const uint16_t sc = scales[i + (int64_t) c * pitch];
            if (sc == 0 || sc > 0x7BFFu) s.bad = 1;
        }
    }
    s.y[tid] = (rot_h128 && sign_neg(tid)) ? -(double) W[i * 128 + tid] : (double) W[i * 128 + tid];
    if (tid < 64) s.saved[tid] = 0;
    __syncthreads();
    if (rot_h128) {
        for (int step = 1; step < 128; step *= 2) {
            if (tid < 64) {
                const int j = tid + (tid & -step);
                const double x = s.y[j], y = s.y[j + step];
                s.y[j] = x + y;
                s.y[j + step] = x - y;
            }
            __syncthreads();
        }
        s.y[tid] /= d_sqrt(128.0);
        __syncthreads();
    }
    for (int c = 0; c < nc; ++c) {
        const uint32_t* cw = codes + (i + (int64_t) c * pitch) * (2 * K);
        if (tid == 0) s.scale = scales[i + (int64_t) c * pitch];
        if (tid < 64) {
            const int q = (tid * K) / 32;
            s.win[tid] = sub4::funnel_r(cw[q], cw[(q + 1) % (2 * K)], (tid * K) & 31) & ((1u << (10 + K)) - 1u);
        }
        __syncthreads();
        gsq_decode<K>(s, false);
        gsq_score(s, a);
    }
    gsq_decode<K>(s, true);
    if (do_gsq) {
        gsq_refit(s, a);
        gsq_score(s, a);
        gsq_decode<K>(s, true);
        gsq_score(s, a);
        gsq_sweep<K>(s, a);
        gsq_refit(s, a);
        gsq_score(s, a);
    }
    if (tid < 2 * K) {
        unsigned v = 0;
#pragma unroll
        for (int b = 0; b < 32; ++b) {
            const int idx = 32 * tid + b;
            v |= ((s.saved[idx / K] >> (idx % K)) & 1u) << b;
        }
        out[i * (2 * K) + tid] = v;
    }
    if (tid == 0) {
        out_scales[i] = (s.bad || s.saved_scale == 0 || s.saved_scale > 0x7BFFu) ? 0x7E00u : s.saved_scale;
    }
}

// ------------------------------------------------------------------------------------------ Decode (for exact verification)
template <int K>
__global__ void mih7_decode_kernel(const uint8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                                   int64_t n_blocks, int rot_h128, float* __restrict__ out) {
    const int64_t blk = (int64_t) blockIdx.x;
    if (blk >= n_blocks) return;
    const int lane = (int) threadIdx.x;  // 32 threads per block
    uint32_t W[2 * K];
    const uint32_t* src = reinterpret_cast<const uint32_t*>(codes + blk * (8 * K));
#pragma unroll
    for (int j = 0; j < 2 * K; ++j) W[j] = src[j];
    const float sc = h2f(scales[blk]);
    const uint32_t E = lane_bits<K>(W, lane);
    float a, b, c, d;
    window_values<K>(E, a, b);
    window_values<K>(E >> K, c, d);
    float vv[4] = {fmul(a, sc), fmul(b, sc), fmul(c, sc), fmul(d, sc)};
    if (rot_h128) {
        sub4::inlane(vv);
#pragma unroll
        for (int m = 0; m < 5; ++m) {
            const float sg = sub4::stage_sign(lane, m);
#pragma unroll
            for (int j = 0; j < 4; ++j) vv[j] = sub4::xstage(vv[j], __shfl_xor_sync(kFull, vv[j], 1 << m), sg);
        }
        float cs[4];
        sub4::finish_consts(lane, cs);
#pragma unroll
        for (int j = 0; j < 4; ++j) vv[j] = fmul(vv[j], cs[j]);
    }
    float* dst = out + blk * 128 + 4 * lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) dst[j] = vv[j];
}

void set_err(char* err, int errlen, const char* m1, const char* m2 = "") {
    if (err && errlen > 0) std::snprintf(err, (size_t) errlen, "%s%s", m1, m2);
}

bool refused(char* err, int errlen) {
    static const bool r = sub4::gpu_refused();
    if (r) set_err(err, errlen, "REFUSED: GPU forbidden in current environment");
    return r;
}

template <int K>
double rms_cached() {
    static const double r = code_rms_c2<K>();
    return r;
}

// Bit-exact fast path when n_cand == 1 && !do_gsq:
// mih7_viterbi_kernel<K> packs K-bit symbols u_p at bit offset p*K into 2*K uint32_t words
// (identical to mih7_gsq_kernel<K>'s repack loop for c==0 with !do_gsq), so copying words and
// enforcing the sticky 0x7E00u scale guard is bit-identical and skips 1:64 FP64 gsq_score work.
// Safe both in-place and out-of-place (no __restrict__).
template <int K>
__global__ void mih7_passthrough_validate_kernel(
    const uint32_t* codes,
    const uint16_t* scales,
    int64_t n_blocks,
    uint32_t* out,
    uint16_t* out_scales) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_blocks) return;
    if (out != codes) {
        const int64_t base = idx * (2 * K);
#pragma unroll
        for (int j = 0; j < 2 * K; ++j) {
            out[base + j] = codes[base + j];
        }
    }
    const uint16_t sc = scales[idx];
    out_scales[idx] = (sc == 0 || sc > 0x7BFFu) ? 0x7E00u : sc;
}

template <int K>
int launch_role(int n_cand, int rot_h128, int do_gsq, int64_t n_blocks, int metric_blocks,
                const float* d_w, const float* d_metric,
                uint8_t* d_cands, uint16_t* d_cand_scales,
                uint8_t* d_out_codes, uint16_t* d_out_scales,
                cudaStream_t st, char* err, int errlen) {
    auto* k_enc = mih7_viterbi_kernel<K>;
    const size_t smem = (size_t) kSteps * K * 32 * sizeof(uint32_t);
    cudaError_t e = cudaFuncSetAttribute(k_enc, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    if (e != cudaSuccess) {
        set_err(err, errlen, "cudaFuncSetAttribute: ", cudaGetErrorString(e));
        return 2;
    }
    k_enc<<<(unsigned) n_blocks, kThreads, smem, st>>>(
        d_w, 0, rms_cached<K>(), n_cand, rot_h128, d_cands, d_cand_scales, n_blocks);
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        set_err(err, errlen, "mih7_viterbi_kernel: ", cudaGetErrorString(e));
        return 2;
    }
    if (n_cand == 1 && !do_gsq) {
        const unsigned threads = 256u;
        const unsigned blocks = (unsigned) ((n_blocks + threads - 1) / threads);
        mih7_passthrough_validate_kernel<K><<<blocks, threads, 0, st>>>(
            reinterpret_cast<const uint32_t*>(d_cands), d_cand_scales,
            n_blocks,
            reinterpret_cast<uint32_t*>(d_out_codes), d_out_scales);
        e = cudaGetLastError();
        if (e != cudaSuccess) {
            set_err(err, errlen, "mih7_passthrough_validate_kernel: ", cudaGetErrorString(e));
            return 2;
        }
        return 0;
    }
    mih7_gsq_kernel<K><<<(unsigned) n_blocks, 128, 0, st>>>(
        d_w, d_metric, metric_blocks,
        reinterpret_cast<const uint32_t*>(d_cands), d_cand_scales,
        n_blocks, n_cand, rot_h128, do_gsq,
        reinterpret_cast<uint32_t*>(d_out_codes), d_out_scales);
    e = cudaGetLastError();
    if (e != cudaSuccess) {
        set_err(err, errlen, "mih7_gsq_kernel: ", cudaGetErrorString(e));
        return 2;
    }
    return 0;
}

template <int K>
int launch_decode(int64_t n_blocks, int rot_h128, const uint8_t* d_codes, const uint16_t* d_scales,
                  float* d_out, cudaStream_t st, char* err, int errlen) {
    mih7_decode_kernel<K><<<(unsigned) n_blocks, 32, 0, st>>>(d_codes, d_scales, n_blocks, rot_h128, d_out);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        set_err(err, errlen, "mih7_decode_kernel: ", cudaGetErrorString(e));
        return 2;
    }
    return 0;
}

}  // namespace m7

extern "C" const char* mih7_tqt_abi_version(void) {
    return "mih7-tqt-encode-abi-1";
}

extern "C" double mih7_c2_code_rms(int k) {
    switch (k) {
        case 1: return m7::rms_cached<1>();
        case 2: return m7::rms_cached<2>();
        case 3: return m7::rms_cached<3>();
        case 4: return m7::rms_cached<4>();
        case 5: return m7::rms_cached<5>();
        case 6: return m7::rms_cached<6>();
        case 7: return m7::rms_cached<7>();
        case 8: return m7::rms_cached<8>();
        default: return -1.0;
    }
}

extern "C" size_t mih7_encode_smem_bytes(int k) {
    return (k >= 1 && k <= 8) ? (size_t) m7::kSteps * (size_t) k * 32u * sizeof(uint32_t) : 0u;
}

extern "C" int mih7_h16_transform_f32_cuda(const float* d_in, float* d_out, int64_t rows, int64_t cols,
                                           void* stream, char* err, int errlen) {
    if (m7::refused(err, errlen)) return 1;
    if (!d_in || !d_out || rows <= 0 || cols <= 0 || (rows % 16) != 0) {
        m7::set_err(err, errlen, "invalid H16 args (rows % 16 == 0, non-null)");
        return 3;
    }
    const int64_t n_groups = rows / 16;
    const int64_t total = n_groups * cols;
    const unsigned threads = 256;
    const unsigned blocks = (unsigned) ((total + threads - 1) / threads);
    m7::h16_transform_kernel<<<blocks, threads, 0, (cudaStream_t) stream>>>(d_in, d_out, n_groups, cols);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        m7::set_err(err, errlen, "h16_transform_kernel: ", cudaGetErrorString(e));
        return 2;
    }
    return 0;
}

extern "C" int mih7_encode_role_cuda(int k, int n_cand, int rot_h128, int do_gsq,
                                     int64_t rows, int64_t cols, int metric_blocks,
                                     const float* d_w, const float* d_metric,
                                     uint8_t* d_cands, uint16_t* d_cand_scales,
                                     uint8_t* d_out_codes, uint16_t* d_out_scales,
                                     void* stream, char* err, int errlen) {
    if (m7::refused(err, errlen)) return 1;
    if (k < 1 || k > 8 || (n_cand != 1 && n_cand != 3) || rows <= 0 || cols <= 0 ||
        (cols % 128) != 0 || !d_w || !d_metric || !d_cands || !d_cand_scales ||
        !d_out_codes || !d_out_scales || metric_blocks < 1 ||
        ((uintptr_t) d_cands | (uintptr_t) d_out_codes) & 3u) {
        m7::set_err(err, errlen, "invalid mih7_encode_role_cuda args");
        return 3;
    }
    const int64_t n_blocks = (rows * cols) / 128;
    if (n_blocks <= 0 || n_blocks > 1048576 || (n_blocks % metric_blocks) != 0) {
        m7::set_err(err, errlen, "invalid n_blocks / metric_blocks");
        return 3;
    }
    auto st = (cudaStream_t) stream;
    const int rh = rot_h128 ? 1 : 0;
    const int gs = do_gsq ? 1 : 0;
    switch (k) {
        case 1: return m7::launch_role<1>(n_cand, rh, gs, n_blocks, metric_blocks, d_w, d_metric, d_cands, d_cand_scales, d_out_codes, d_out_scales, st, err, errlen);
        case 2: return m7::launch_role<2>(n_cand, rh, gs, n_blocks, metric_blocks, d_w, d_metric, d_cands, d_cand_scales, d_out_codes, d_out_scales, st, err, errlen);
        case 3: return m7::launch_role<3>(n_cand, rh, gs, n_blocks, metric_blocks, d_w, d_metric, d_cands, d_cand_scales, d_out_codes, d_out_scales, st, err, errlen);
        case 4: return m7::launch_role<4>(n_cand, rh, gs, n_blocks, metric_blocks, d_w, d_metric, d_cands, d_cand_scales, d_out_codes, d_out_scales, st, err, errlen);
        case 5: return m7::launch_role<5>(n_cand, rh, gs, n_blocks, metric_blocks, d_w, d_metric, d_cands, d_cand_scales, d_out_codes, d_out_scales, st, err, errlen);
        case 6: return m7::launch_role<6>(n_cand, rh, gs, n_blocks, metric_blocks, d_w, d_metric, d_cands, d_cand_scales, d_out_codes, d_out_scales, st, err, errlen);
        case 7: return m7::launch_role<7>(n_cand, rh, gs, n_blocks, metric_blocks, d_w, d_metric, d_cands, d_cand_scales, d_out_codes, d_out_scales, st, err, errlen);
        case 8: return m7::launch_role<8>(n_cand, rh, gs, n_blocks, metric_blocks, d_w, d_metric, d_cands, d_cand_scales, d_out_codes, d_out_scales, st, err, errlen);
        default: return 3;
    }
}

extern "C" int mih7_decode_role_cuda(int k, int rot_h128, int64_t n_blocks,
                                     const uint8_t* d_codes, const uint16_t* d_scales,
                                     float* d_out, void* stream, char* err, int errlen) {
    if (m7::refused(err, errlen)) return 1;
    if (k < 1 || k > 8 || n_blocks <= 0 || !d_codes || !d_scales || !d_out ||
        ((uintptr_t) d_codes & 3u)) {
        m7::set_err(err, errlen, "invalid mih7_decode_role_cuda args");
        return 3;
    }
    auto st = (cudaStream_t) stream;
    const int rh = rot_h128 ? 1 : 0;
    switch (k) {
        case 1: return m7::launch_decode<1>(n_blocks, rh, d_codes, d_scales, d_out, st, err, errlen);
        case 2: return m7::launch_decode<2>(n_blocks, rh, d_codes, d_scales, d_out, st, err, errlen);
        case 3: return m7::launch_decode<3>(n_blocks, rh, d_codes, d_scales, d_out, st, err, errlen);
        case 4: return m7::launch_decode<4>(n_blocks, rh, d_codes, d_scales, d_out, st, err, errlen);
        case 5: return m7::launch_decode<5>(n_blocks, rh, d_codes, d_scales, d_out, st, err, errlen);
        case 6: return m7::launch_decode<6>(n_blocks, rh, d_codes, d_scales, d_out, st, err, errlen);
        case 7: return m7::launch_decode<7>(n_blocks, rh, d_codes, d_scales, d_out, st, err, errlen);
        case 8: return m7::launch_decode<8>(n_blocks, rh, d_codes, d_scales, d_out, st, err, errlen);
        default: return 3;
    }
}
