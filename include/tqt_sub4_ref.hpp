// tqt_sub4_ref.hpp - host side of the TQT-sub4 study: encoder tables, the reference (bit-indexed) decoder, the
// kernel lane-schedule emulation, the tail-biting Viterbi encoder, metrics.  CPU only.  C++20.
//
// The encoder generalises vendor/tqt/tqt_ref.hpp encode_block / viterbi_tb (TQT-c2, TQT-CLAMP-1) from 8 to
// KV new bits per step with the same tie rules, scale candidates and rounding; for KV = 8 and CODE = c2 it is that
// encoder bit for bit (tests/test_sub4_cpu.cpp T1).  Tables exist only on the encoder side; the decoders compute.
#pragma once

#include "tqt_ref.hpp"  // vendor/tqt (rot128_double, unrot128, double_to_f16_rne, f16_to_double)
#include "tqt_sub4_core.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace sub4 {

constexpr int kStates = 1024, kSteps = 64, kBlock = 128;

struct CodeTable {
    std::vector<float> v0, v1;  // unscaled values of every L-bit window
    double rms = 0.0;           // RMS of the code (sum order as tqt_ref PairTable)
};

template <int KV, int CODE>
const CodeTable& code_table() {
    static const CodeTable t = [] {
        constexpr uint32_t n = 1u << Rate<KV>::L;
        CodeTable c;
        c.v0.resize(n);
        c.v1.resize(n);
        double ss = 0.0;
        for (uint32_t w = 0; w < n; ++w) {
            window_values<KV, CODE>(w, c.v0[w], c.v1[w]);
            ss += (double) c.v0[w] * c.v0[w] + (double) c.v1[w] * c.v1[w];
        }
        c.rms = std::sqrt(ss / (2.0 * n));
        return c;
    }();
    return t;
}

inline uint32_t stream_bit(const uint8_t* B, int nbits, int i) {
    i %= nbits;
    return (B[i >> 3] >> (i & 7)) & 1u;
}

/// Reference decode: windows read bit by bit from the circular stream, code values from the core, the r2 TQT
/// reference un-rotation (add / sub butterflies).  Independent of the lane schedule.
template <int KV, int CODE>
inline void ref_decode_block(const uint8_t* B, uint16_t scale, bool rot, float* plain) {
    constexpr int nbits = 64 * KV, L = Rate<KV>::L;
    const float s = f16_to_f32_host(scale);
    float r[kBlock];
    for (int p = 0; p < kSteps; ++p) {
        uint32_t w = 0;
        for (int j = 0; j < L; ++j) w |= stream_bit(B, nbits, KV * p + j) << j;
        float a, b;
        window_values<KV, CODE>(w, a, b);
        r[2 * p] = a * s;
        r[2 * p + 1] = b * s;
    }
    if (rot) tqt_ref::tqt::unrot128(r, plain);
    else std::memcpy(plain, r, sizeof(r));
}

/// The CUDA kernel's lane schedule with the same core calls (32 lanes, funnel-shift windows, FFMA butterflies).
template <int KV, int CODE>
inline void lane_decode_block(const uint8_t* B, uint16_t scale, bool rot, float* plain) {
    uint32_t W[16];
    for (uint32_t k = 0; k < Rate<KV>::words_per_block; ++k)
        W[k] = (uint32_t) B[4 * k] | ((uint32_t) B[4 * k + 1] << 8) | ((uint32_t) B[4 * k + 2] << 16) |
               ((uint32_t) B[4 * k + 3] << 24);
    const float s = h2f(scale);
    float v[32][4];
    for (int lane = 0; lane < 32; ++lane) {
        lane_values<KV, CODE>(lane_bits<KV>(W, lane), s, v[lane]);
        if (rot) inlane(v[lane]);
    }
    if (rot) {
        for (int m = 0; m < 5; ++m) {
            float nv[32][4];
            for (int lane = 0; lane < 32; ++lane)
                for (int j = 0; j < 4; ++j) nv[lane][j] = xstage(v[lane][j], v[lane ^ (1 << m)][j], stage_sign(lane, m));
            std::memcpy(v, nv, sizeof(nv));
        }
        for (int lane = 0; lane < 32; ++lane) {
            float cs[4];
            finish_consts(lane, cs);
            for (int j = 0; j < 4; ++j) v[lane][j] = fmul(v[lane][j], cs[j]);
        }
    }
    for (int lane = 0; lane < 32; ++lane)
        for (int j = 0; j < 4; ++j) plain[4 * lane + j] = v[lane][j];
}

/// Tail-biting Viterbi (2 passes) over the 1024-state trellis, KV new bits per step.  State T_p = stream bits
/// [KV (p+1), KV (p+1) + 10); step p moves (u | (T_p low (10-KV) bits) << KV) -> T_p and emits window
/// u | T_p << KV.  Ties: the first smallest u (strict <), the first smallest end state - as tqt_ref viterbi_tb.
template <int KV, int CODE>
inline float viterbi_tb(const float* t, uint8_t* B /* 8 KV bytes out */) {
    const CodeTable& tb = code_table<KV, CODE>();
    constexpr int NU = 1 << KV, LOWM = (1 << (10 - KV)) - 1;
    static thread_local std::vector<uint8_t> back((size_t) kSteps * kStates);
    std::vector<float> cur(kStates), nxt(kStates);
    const float inf = std::numeric_limits<float>::infinity();
    int start = -1;
    float best_end = inf;
    for (int pass = 0; pass < 2; ++pass) {
        for (int s = 0; s < kStates; ++s) cur[s] = (pass == 0 || s == start) ? 0.0f : inf;
        for (int p = 0; p < kSteps; ++p) {
            const float t0 = t[2 * p], t1 = t[2 * p + 1];
            uint8_t* bk = back.data() + (size_t) p * kStates;
            for (int ns = 0; ns < kStates; ++ns) {
                const float* old = cur.data() + ((ns & LOWM) << KV);
                const uint32_t wb = (uint32_t) ns << KV;
                float best = inf;
                int arg = 0;
                for (int u = 0; u < NU; ++u) {
                    const float d0 = tb.v0[wb | (uint32_t) u] - t0, d1 = tb.v1[wb | (uint32_t) u] - t1;
                    const float cost = old[u] + d0 * d0 + d1 * d1;
                    if (cost < best) { best = cost; arg = u; }
                }
                nxt[ns] = best;
                bk[ns] = (uint8_t) arg;
            }
            std::swap(cur, nxt);
        }
        if (pass == 0) start = (int) (std::min_element(cur.begin(), cur.end()) - cur.begin());
        else best_end = cur[start];
    }
    std::memset(B, 0, 8 * KV);
    int s = start;
    for (int p = kSteps - 1; p >= 0; --p) {
        const int u = back[(size_t) p * kStates + s];
        for (int j = 0; j < KV; ++j)
            if ((u >> j) & 1) B[(KV * p + j) >> 3] |= (uint8_t) (1u << ((KV * p + j) & 7));
        s = u | ((s & LOWM) << KV);
    }
    return best_end;
}

struct Encoded {
    std::array<uint8_t, 64> B{};  // 8 KV bytes used
    uint16_t scale = 0;
    double sse = 0.0;
    float path = 0.0f;
};

/// Encode 128 plain weights: (optional) rotation, n_cand FP16 scales around rms(r)/rms(code) (TQT-CLAMP-1),
/// Viterbi, keep the candidate with the smallest plain-basis SSE (= tqt_ref encode_block for KV 8 / c2 / rot).
template <int KV, int CODE>
inline Encoded encode_block(const float* w, bool rot, int n_cand = 3) {
    const CodeTable& tb = code_table<KV, CODE>();
    double r[kBlock];
    if (rot) tqt_ref::tqt::rot128_double(w, r);
    else for (int i = 0; i < kBlock; ++i) r[i] = w[i];
    double ss = 0.0;
    for (double x : r) ss += x * x;
    const double base = std::sqrt(ss / kBlock) / tb.rms;
    Encoded best;
    best.sse = std::numeric_limits<double>::infinity();
    static const double mult[5] = {1.0, 0.9, 1.1, 0.8, 1.2};
    for (int ci = 0; ci < std::max(1, std::min(n_cand, 5)); ++ci) {
        uint16_t sh = tqt_ref::tqt::double_to_f16_rne(base * mult[ci] > 0 ? base * mult[ci] : 1.0);
        if ((sh & 0x7FFFu) > 0x7BFFu) sh = 0x7BFFu;  // TQT-CLAMP-1
        const double s = tqt_ref::tqt::f16_to_double(sh);
        float t[kBlock];
        for (int i = 0; i < kBlock; ++i) t[i] = (float) (r[i] / s);
        Encoded e;
        e.scale = sh;
        e.path = viterbi_tb<KV, CODE>(t, e.B.data());
        float plain[kBlock];
        ref_decode_block<KV, CODE>(e.B.data(), sh, rot, plain);
        double se = 0.0;
        for (int i = 0; i < kBlock; ++i) se += ((double) plain[i] - w[i]) * ((double) plain[i] - w[i]);
        e.sse = se;
        if (se < best.sse) best = e;
    }
    return best;
}

struct Metrics {
    double mse = 0, nmse = 0, sqnr_db = 0, cosine = 0, max_abs = 0;
};
inline Metrics metrics(const float* x, const float* y, size_t n) {
    double se = 0, sx = 0, sy = 0, sxy = 0, mx = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = (double) y[i] - x[i];
        se += d * d;
        sx += (double) x[i] * x[i];
        sy += (double) y[i] * y[i];
        sxy += (double) x[i] * y[i];
        mx = std::max(mx, std::fabs(d));
    }
    Metrics m;
    m.mse = se / (double) n;
    m.nmse = se / sx;
    m.sqnr_db = 10.0 * std::log10(sx / se);
    m.cosine = sxy / std::sqrt(sx * sy);
    m.max_abs = mx;
    return m;
}

}  // namespace sub4
