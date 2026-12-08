// tqt_ref.hpp - TQT-c2 (TQT, TQT-c2 `tqt-c2-v1`) C++ host reference: decoder, encoder, RVQ4 comparison model.
//
// Header-only, host-only, no dependencies beyond the C++17 standard library.  Bit-level contract (also codec4_tqt/
// tqt_spec.py, an independent exact-arithmetic re-derivation, and tests/golden/tqt_golden_v1.txt):
//   pair p of a 128-weight block:  w = (B_p | B_{p+1}<<8 | B_{p+2}<<16) & 0x3FFFF (indices mod 64)
//   c2 (uint32):                   x = (w*0x9E3779B1 + 0x7F4A7C15) << 14; y = rotl(x,16);
//                                  z = y*0x2C1B3C6D + 0x9E3779B9; z2 = z*0x297A2D39 + 0x7F4A7C15
//                                  h(v) = (v & 0x8FFF8FFF) ^ 0x3B603B60  (two FP16, low half = weight 2p)
//   u = FP16 RNE(h(z) + h(z2)) per half;  rotated weight r = u * s in FP32 (exact);
//   plain weight = D H r / sqrt(128) in FP32, lane butterfly order of tqt_device.cuh unrot128.
// The decoder follows TQT-c2 @ 559f40f (Apache-2.0) docs/reference/formats.md:71-119 and dequant.cpp:460-479; the
// encoder (tail-biting Viterbi over 1024 states x 256 branches) is our own implementation of formats.md:99-105
// without GPTQ/BlockLDLQ (plain MSE), so its quality is a lower bound for the format, not TQT-c2's encoder.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace tqt_ref::tqt {

constexpr uint32_t kHA = 0x9E3779B1u, kHB = 0x7F4A7C15u;
constexpr uint32_t kM1 = 0x2C1B3C6Du, kA1 = 0x9E3779B9u;
constexpr uint32_t kM2 = 0x297A2D39u, kA2 = 0x7F4A7C15u;
constexpr uint32_t kHMask = 0x8FFF8FFFu, kHXor = 0x3B603B60u;
constexpr uint32_t kS1[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};  // TQ4 basis signs
constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr int kBlock = 128, kStreamBytes = 64, kPairs = 64, kStates = 1024;

inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
inline float u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

// ---------------------------------------------------------------- FP16 (exact via binary64)
inline double f16_to_double(uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 0x1F, m = h & 0x3FF;
    double v;
    if (e == 0) v = std::ldexp((double) m, -24);
    else if (e == 31) v = m ? std::numeric_limits<double>::quiet_NaN() : std::numeric_limits<double>::infinity();
    else v = std::ldexp((double) (1024 + m), e - 25);
    return s ? -v : v;
}

// Round a binary64 value to FP16, nearest-even, overflow -> inf (IEEE; = PTX cvt.rn.f16.f32 on finite inputs).
inline uint16_t double_to_f16_rne(double x) {
    if (std::isnan(x)) return (uint16_t) (std::signbit(x) ? 0xFE00u : 0x7E00u);
    const uint16_t sign = std::signbit(x) ? 0x8000u : 0u;
    const double a = std::fabs(x);
    if (a == 0.0) return sign;
    if (a >= 65520.0) return (uint16_t) (sign | 0x7C00u);
    int e2;
    (void) std::frexp(a, &e2);  // a = f * 2^e2, f in [0.5, 1)
    int e = e2 - 1;              // a in [2^e, 2^(e+1))
    if (e < -14) {
        const double q = std::nearbyint(std::ldexp(a, 24));  // quantum 2^-24, ties to even (default FP env)
        return (uint16_t) (sign | (uint16_t) q);              // q == 1024 is the smallest normal
    }
    double q = std::nearbyint(std::ldexp(a, 10 - e));  // in [1024, 2048]
    if (q == 2048.0) { q = 1024.0; ++e; }
    if (e > 15) return (uint16_t) (sign | 0x7C00u);
    return (uint16_t) (sign | (uint16_t) ((e + 15) << 10) | (uint16_t) (q - 1024.0));
}

inline uint16_t f16_add_rne(uint16_t a, uint16_t b) {  // exact sum in binary64 (any two finite FP16), one rounding
    return double_to_f16_rne(f16_to_double(a) + f16_to_double(b));
}

inline float f16_to_float(uint16_t h) { return (float) f16_to_double(h); }  // exact

// ---------------------------------------------------------------- code c2
inline uint32_t window18(const uint8_t* B, int p) {
    return ((uint32_t) B[p & 63] | ((uint32_t) B[(p + 1) & 63] << 8) | ((uint32_t) B[(p + 2) & 63] << 16)) & 0x3FFFFu;
}

inline void c2_hash(uint32_t w, uint32_t& h1, uint32_t& h2) {
    const uint32_t x = (w * kHA + kHB) << 14;
    const uint32_t y = (x << 16) | (x >> 16);
    const uint32_t z = y * kM1 + kA1, z2 = z * kM2 + kA2;
    h1 = (z & kHMask) ^ kHXor;
    h2 = (z2 & kHMask) ^ kHXor;
}

// The two unscaled FP16 weights of window w (low = weight 2p).
inline void pair_f16(uint32_t w, uint16_t& lo, uint16_t& hi) {
    uint32_t h1, h2;
    c2_hash(w, h1, h2);
    lo = f16_add_rne((uint16_t) (h1 & 0xFFFFu), (uint16_t) (h2 & 0xFFFFu));
    hi = f16_add_rne((uint16_t) (h1 >> 16), (uint16_t) (h2 >> 16));
}

inline bool sign_neg(int i) { return (kS1[i >> 5] >> (i & 31)) & 1u; }

// ---------------------------------------------------------------- rotation (FP32, lane order of the device code)
inline void unrot128(const float* r, float* out) {
    float v[32][4];
    for (int l = 0; l < 32; ++l) {
        const float x0 = r[4 * l], x1 = r[4 * l + 1], x2 = r[4 * l + 2], x3 = r[4 * l + 3];
        const float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
        v[l][0] = a0 + a2; v[l][2] = a0 - a2; v[l][1] = a1 + a3; v[l][3] = a1 - a3;
    }
    for (int m = 0; m < 5; ++m) {
        float nv[32][4];
        for (int l = 0; l < 32; ++l) {
            const int pl = l ^ (1 << m);
            const bool hi = (l >> m) & 1;
            for (int j = 0; j < 4; ++j) nv[l][j] = hi ? (v[pl][j] - v[l][j]) : (v[l][j] + v[pl][j]);
        }
        std::memcpy(v, nv, sizeof(v));
    }
    for (int l = 0; l < 32; ++l)
        for (int j = 0; j < 4; ++j) {
            const float t = v[l][j] * kInvSqrt128;
            out[4 * l + j] = sign_neg(4 * l + j) ? -t : t;
        }
}

// Forward rotation r = H D x / sqrt(128) in binary64 (encoder side; any accurate rotation is acceptable there).
inline void rot128_double(const float* x, double* r) {
    double v[kBlock];
    for (int i = 0; i < kBlock; ++i) v[i] = sign_neg(i) ? -(double) x[i] : (double) x[i];
    for (int len = 1; len < kBlock; len <<= 1)
        for (int i = 0; i < kBlock; i += 2 * len)
            for (int k = i; k < i + len; ++k) {
                const double a = v[k], b = v[k + len];
                v[k] = a + b;
                v[k + len] = a - b;
            }
    for (int i = 0; i < kBlock; ++i) r[i] = v[i] / std::sqrt(128.0);
}

// ---------------------------------------------------------------- block decode (the Codec 4 contract)
inline void decode_block(const uint8_t* B, uint16_t scale_bits, float* rot, float* plain) {
    const float s = f16_to_float(scale_bits);
    for (int p = 0; p < kPairs; ++p) {
        uint16_t lo, hi;
        pair_f16(window18(B, p), lo, hi);
        rot[2 * p] = f16_to_float(lo) * s;       // exact in FP32
        rot[2 * p + 1] = f16_to_float(hi) * s;
    }
    unrot128(rot, plain);
}

// ---------------------------------------------------------------- encoder
struct PairTable {  // unscaled decoded values of every 18-bit window
    std::vector<float> v0, v1;
    double rms = 0.0;
    PairTable() : v0(1u << 18), v1(1u << 18) {
        double ss = 0.0;
        for (uint32_t w = 0; w < (1u << 18); ++w) {
            uint16_t lo, hi;
            pair_f16(w, lo, hi);
            v0[w] = f16_to_float(lo);
            v1[w] = f16_to_float(hi);
            ss += (double) v0[w] * v0[w] + (double) v1[w] * v1[w];
        }
        rms = std::sqrt(ss / (2.0 * (1u << 18)));
    }
};
inline const PairTable& pair_table() {
    static const PairTable t;
    return t;
}

// Tail-biting Viterbi over the 1024-state trellis.  State T_p = (B_{p+1}, B_{p+2} & 3) = B_{p+1} | (B_{p+2}&3) << 8;
// step p moves T_{p-1} = (B_p, b) to T_p = (B_{p+1}, c) with B_{p+1} & 3 == b and emits window
// w_p = B_p | B_{p+1} << 8 | c << 16.  Pass 1 starts from every state; pass 2 restarts from pass 1's best end state and
// must end in it (T_63 == T_{-1}), which makes the stream tail-biting.  Returns the path cost of pass 2.
inline float viterbi_tb(const float* t /*128 targets*/, uint8_t* B /*64 out*/) {
    const PairTable& tb = pair_table();
    static thread_local std::vector<uint8_t> back((size_t) kPairs * kStates);
    std::vector<float> cur(kStates), nxt(kStates);
    const float inf = std::numeric_limits<float>::infinity();
    int start = -1;
    float best_end = inf;
    for (int pass = 0; pass < 2; ++pass) {
        for (int s = 0; s < kStates; ++s) cur[s] = (pass == 0 || s == start) ? 0.0f : inf;
        for (int p = 0; p < kPairs; ++p) {
            const float t0 = t[2 * p], t1 = t[2 * p + 1];
            uint8_t* bk = back.data() + (size_t) p * kStates;
            for (int B1 = 0; B1 < 256; ++B1) {
                const float* old = cur.data() + ((B1 & 3) << 8);  // states (B0, b = B1 & 3), B0 = 0..255
                for (int c = 0; c < 4; ++c) {
                    const uint32_t wb = ((uint32_t) B1 << 8) | ((uint32_t) c << 16);
                    float best = inf;
                    int arg = 0;
                    for (int B0 = 0; B0 < 256; ++B0) {
                        const float d0 = tb.v0[wb | B0] - t0, d1 = tb.v1[wb | B0] - t1;
                        const float cost = old[B0] + d0 * d0 + d1 * d1;
                        if (cost < best) { best = cost; arg = B0; }
                    }
                    const int ns = B1 | (c << 8);
                    nxt[ns] = best;
                    bk[ns] = (uint8_t) arg;
                }
            }
            std::swap(cur, nxt);
        }
        if (pass == 0) {
            start = (int) (std::min_element(cur.begin(), cur.end()) - cur.begin());
        } else {
            best_end = cur[start];
        }
    }
    // backtrack from T_63 == start: T_p = (B_{p+1}, low2(B_{p+2})), back[p][T_p] = B_p
    int s = start;
    for (int p = kPairs - 1; p >= 0; --p) {
        const int Bp = back[(size_t) p * kStates + s];
        B[p] = (uint8_t) Bp;
        s = Bp | ((s & 3) << 8);  // T_{p-1} = (B_p, B_{p+1} & 3)
    }
    return best_end;
}

struct EncodedBlock {
    std::array<uint8_t, kStreamBytes> B{};
    uint16_t scale = 0;
    double sse = 0.0;    // plain-basis squared error of the decoded block
    float path = 0.0f;   // Viterbi path metric (in target units) of the chosen scale
};

// Encode 128 plain-basis weights: rotate, try n_cand FP16 scales around rms(r)/rms(code), keep the best decode.
inline EncodedBlock encode_block(const float* w, int n_cand = 3) {
    const PairTable& tb = pair_table();
    double r[kBlock];
    rot128_double(w, r);
    double ss = 0.0;
    for (double x : r) ss += x * x;
    const double base = std::sqrt(ss / kBlock) / tb.rms;
    EncodedBlock best;
    best.sse = std::numeric_limits<double>::infinity();
    static const double mult[5] = {1.0, 0.9, 1.1, 0.8, 1.2};
    for (int ci = 0; ci < std::max(1, std::min(n_cand, 5)); ++ci) {
        uint16_t sh = double_to_f16_rne(base * mult[ci] > 0 ? base * mult[ci] : 1.0);
        if ((sh & 0x7FFFu) > 0x7BFFu) sh = 0x7BFFu;  // TQT-CLAMP-1 (eval-r3 / port-r2): finite scales only, 0x7BFF = 65504
        const double s = f16_to_double(sh);
        float t[kBlock];
        for (int i = 0; i < kBlock; ++i) t[i] = (float) (r[i] / s);
        EncodedBlock e;
        e.scale = sh;
        e.path = viterbi_tb(t, e.B.data());
        float rot[kBlock], plain[kBlock];
        decode_block(e.B.data(), sh, rot, plain);
        double se = 0.0;
        for (int i = 0; i < kBlock; ++i) se += ((double) plain[i] - w[i]) * ((double) plain[i] - w[i]);
        e.sse = se;
        if (se < best.sse) best = e;
    }
    return best;
}

// ---------------------------------------------------------------- TQT RVQ4_FWHT64 comparison model
// The decode is channel_b_v2_decompress.cu:263-290 (two 256 x 4 FP16 codebooks, inverse FWHT64 in the warp's lane
// order, * 0.125, column-tile signs, FP16 row scale).  The ENCODER here (k-means codebooks + greedy residual search
// + RMS row scale) is our stand-in: the real TQT packer was not provided, so RVQ4 numbers are for this encoder.
struct Rvq4Codebooks {
    std::vector<uint16_t> cb1, cb2;  // 256 x 4 FP16
};

inline void fwht64_lane_order(const float* c, float* y) {  // y = H64 c, FP32, lane order of the v2 kernel
    float v[32][2];
    for (int l = 0; l < 32; ++l) {
        const float a = c[2 * l], b = c[2 * l + 1];
        v[l][0] = a + b;
        v[l][1] = a - b;
    }
    for (int mask = 1; mask < 32; mask <<= 1) {
        float nv[32][2];
        for (int l = 0; l < 32; ++l) {
            const int pl = l ^ mask;
            const bool hi = (l & mask) != 0;
            for (int j = 0; j < 2; ++j) nv[l][j] = hi ? (v[pl][j] - v[l][j]) : (v[l][j] + v[pl][j]);
        }
        std::memcpy(v, nv, sizeof(v));
    }
    for (int l = 0; l < 32; ++l) { y[2 * l] = v[l][0]; y[2 * l + 1] = v[l][1]; }
}

// Exact v2 tile decode (codes i1[16], i2[16]; 64 sign bits; FP16 row scale) -> 64 FP32 weights.
inline void rvq4_decode_tile(const Rvq4Codebooks& cb, const uint8_t* i1, const uint8_t* i2, uint64_t signs,
                             uint16_t row_scale, float* out) {
    float c[64], y[64];
    for (int m = 0; m < 64; ++m) {
        const int g = m >> 2, j = m & 3;
        c[m] = f16_to_float(cb.cb1[i1[g] * 4 + j]) + f16_to_float(cb.cb2[i2[g] * 4 + j]);
    }
    fwht64_lane_order(c, y);
    const float sc = f16_to_float(row_scale);
    for (int e = 0; e < 64; ++e) {
        const float sgn = ((signs >> e) & 1ull) ? -1.0f : 1.0f;
        out[e] = ((y[e] * 0.125f) * sgn) * sc;
    }
}

}  // namespace tqt_ref::tqt
