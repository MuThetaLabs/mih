// Offline C2 refinement. CPU runs the same 128-lane phases serially.
// All reductions and replacement ties have a fixed order. A is symmetric.
#pragma once
#include "tqt_sub4_enc_core.hpp"
namespace reference {
using sub4enc::h2d;
using sub4enc::d2h_rne;
using sub4enc::d_add;
using sub4enc::d_mul;

#if defined(__CUDA_ARCH__)
constexpr int stride = 128;
SUB4_HD int lane() { return int(threadIdx.x); }
SUB4_HD void sync() { __syncthreads(); }
#else
constexpr int stride = 1;
SUB4_HD int lane() { return 0; }
SUB4_HD void sync() {}
#endif

struct State {
    double y[128], u[128], grad[128], tmp[128], den[128], delta[10];
    unsigned win[64], saved[64], choice[128];
    double best;
    uint16_t scale, saved_scale;
    int bad;
};

SUB4_HD bool finite64(double x) {
    return ((sub4enc::d2u(x) >> 52) & 2047u) != 2047u;
}
SUB4_HD void sum(State& s, bool two) {
    sync();
    for (int step = 64; step; step >>= 1) {
        for (int i = lane(); i < step; i += stride) {
            s.tmp[i] = d_add(s.tmp[i], s.tmp[i + step]);
            if (two) s.den[i] = d_add(s.den[i], s.den[i + step]);
        }
        sync();
    }
}

// Recompute the full quadratic from the actual rounded scale. Save both the
// symbols and scale on strict improvement. Ties keep the earlier candidate.
SUB4_HD void score(State& s, const float* a) {
    for (int i = lane(); i < 128; i += stride)
        s.den[i] = d_mul(h2d(s.scale), s.u[i]) - s.y[i];
    sync();
    for (int i = lane(); i < 128; i += stride) {
        double g = 0;
        for (int j = 0; j < 128; ++j) g = d_add(g, d_mul(s.den[j], a[128*j+i]));
        s.grad[i] = g;
        s.tmp[i] = d_mul(g, s.den[i]);
    }
    sum(s, false);
    const bool take = s.tmp[0] < s.best;
    if (take)
        for (int i = lane(); i < 64; i += stride) s.saved[i] = s.win[i];
    sync();
    if (!lane()) {
        if (!finite64(s.tmp[0])) s.bad = 1;
        if (take) { s.best = s.tmp[0]; s.saved_scale = s.scale; }
    }
    sync();
}

template<int K> SUB4_HD void decode(State& s, bool restore) {
    for (int i = lane(); i < 64; i += stride) {
        if (restore) s.win[i] = s.saved[i];
        float x, y;
        sub4::window_values<K, sub4::kC2>(s.win[i], x, y);
        s.u[2*i] = x;
        s.u[2*i+1] = y;
    }
    if (restore && !lane()) s.scale = s.saved_scale;
    sync();
}

SUB4_HD void refit(State& s, const float* a) {
    for (int i = lane(); i < 128; i += stride) {
        double q = 0;
        for (int j = 0; j < 128; ++j) q = d_add(q, d_mul(s.u[j], a[128*j+i]));
        s.tmp[i] = d_mul(q, s.y[i]);
        s.den[i] = d_mul(q, s.u[i]);
    }
    sum(s, true);
    if (!lane() && s.den[0] > 0) {
        const double f = s.tmp[0] / s.den[0];
        if (finite64(f) && f > 0) {
            uint16_t v = d2h_rne(f < 0x1p-24 ? 0x1p-24 : (f > 65504. ? 65504. : f));
            if (v && v <= 0x7bff) s.scale = v;
        }
    }
    sync();
}

// A symbol p appears only in the pair at p and the preceding ceil(10/K)
// pairs. Mask the partially covered last window, including p close to zero.
template<int K>
SUB4_HD unsigned changed(const State& s, int p, int back, unsigned mask) {
    return (s.win[(p-back)&63] ^ (mask << (back*K))) & ((1u<<(10+K))-1);
}
SUB4_HD int coord(int p, int i) { return 2*((p-(i>>1))&63) + (i&1); }

template<int K>
SUB4_HD void sweep(State& s, const float* a) {
    constexpr int J = 1 + (10+K-1)/K;
    constexpr int N = 2*J;
    const double sc = h2d(s.scale);
#if defined(__CUDA_ARCH__)
#pragma unroll 1
#endif
    for (int p = 0; p < 64; ++p) {
        for (int m = lane(); m < (1<<K); m += stride) {
            double d[N];
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
            for (int b = 0; b < J; ++b) {
                float x,y;
                sub4::window_values<K,sub4::kC2>(changed<K>(s,p,b,m),x,y);
                const int t = coord(p,2*b);
                d[2*b] = d_mul(sc, x-s.u[t]);
                d[2*b+1] = d_mul(sc, y-s.u[t+1]);
            }
            double cost = 0;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
            for (int i = 0; i < N; ++i) {
                const int t = coord(p,i);
                double g = 0;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
                for (int j = 0; j < N; ++j)
                    g = d_add(g, d_mul(d[j], a[128*coord(p,j)+t]));
                cost = d_add(cost, d_mul(d[i], d_add(2*s.grad[t],g)));
            }
            s.tmp[m] = cost;
            s.choice[m] = m;
        }
        sync();
        for (int width = 1<<K; width > 1; width >>= 1) {
            for (int t = lane(); t < width/2; t += stride) {
                int j = t + width/2;
                if (s.tmp[j] < s.tmp[t] || (s.tmp[j] == s.tmp[t] && s.choice[j] < s.choice[t])) {
                    s.tmp[t] = s.tmp[j];
                    s.choice[t] = s.choice[j];
                }
            }
            sync();
        }
        const unsigned best = s.choice[0];
        if (best) {
            for (int b = lane(); b < J; b += stride) {
                float x,y;
                const int t = coord(p,2*b);
                const unsigned win = changed<K>(s,p,b,best);
                sub4::window_values<K,sub4::kC2>(win,x,y);
                s.delta[2*b] = d_mul(sc,x-s.u[t]);
                s.delta[2*b+1] = d_mul(sc,y-s.u[t+1]);
                s.win[t/2] = win;
                s.u[t] = x;
                s.u[t+1] = y;
            }
            sync();
            for (int i = lane(); i < 128; i += stride) {
                double g = s.grad[i];
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
                for (int j = 0; j < N; ++j)
                    g = d_add(g, d_mul(s.delta[j], a[128*coord(p,j)+i]));
                s.grad[i] = g;
            }
        }
        sync();
    }
}

// Each input contains one or three closed paths, strided by pitch blocks.
// The CPU entry can also check the post-initial-refit sweep in isolation.
template<int K>
SUB4_HD void refine(State& s, const float* w, const float* a, const uint32_t* codes,
                    const uint16_t* scales, int pitch, int nc, uint32_t* out,
                    uint16_t* scale_out, bool initial_fit = true) {
    if (!lane()) {
        s.best = 1e300;
        s.saved_scale = 0;
        s.bad = 0;
        for (int c=0; c<nc; ++c)
            if (scales[c*pitch] > 0x7bff) s.bad = 1;
    }
    for (int i=lane(); i<128; i+=stride) {
        s.y[i] = sub4enc::sign_neg(i) ? -double(w[i]) : double(w[i]);
        if (i<64) s.saved[i] = 0;
    }
    sync();
    for (int step=1; step<128; step*=2) {
        for (int i=lane(); i<64; i+=stride) {
            const int j = i + (i & -step);
            double x=s.y[j], y=s.y[j+step];
            s.y[j]=x+y;
            s.y[j+step]=x-y;
        }
        sync();
    }
    for (int i=lane(); i<128; i+=stride) s.y[i] /= sub4enc::d_sqrt(128.);
    sync();
    for (int c=0; c<nc; ++c) {
        const uint32_t* cw = codes + c*pitch*2*K;
        if (!lane()) s.scale = scales[c*pitch];
        for (int i=lane(); i<64; i+=stride) {
            int q = i*K/32;
            s.win[i] = sub4::funnel_r(cw[q],cw[(q+1)%(2*K)],i*K&31) & ((1u<<(10+K))-1);
        }
        sync();
        decode<K>(s,false);
        score(s,a);
    }
    decode<K>(s,true);
    if (initial_fit) {
        refit(s,a);
        score(s,a);
        decode<K>(s,true);
    }
    // Rebuild the gradient from the retained stream even after a rejected fit.
    score(s,a);
    sweep<K>(s,a);
    refit(s,a);
    score(s,a);
    for (int i=lane(); i<2*K; i+=stride) {
        unsigned v = 0;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int b=0; b<32; ++b) {
            int index = 32*i + b;
            v |= ((s.saved[index/K] >> (index%K)) & 1u) << b;
        }
        out[i] = v;
    }
    // Reserved nonfinite scale is a sticky rejection marker, never serialized.
    if (!lane()) *scale_out = s.bad ? 0x7e00u : s.saved_scale;
}
}  // namespace reference 