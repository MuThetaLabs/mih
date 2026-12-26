// tqt_sub4_core.hpp - sub-4-bit table-free register-decoded trellis codecs ("TQT-sub4"): the decode arithmetic, ONE
// source for the CUDA kernel (src/tqt_sub4_decode.cu) and the CPU lane-schedule emulation (tests/test_sub4_cpu.cpp).
//
// Family: bit-shift trellis over a 128-weight block, 64 steps of 2 weights (V = 2), KV new bits per step, a 10-bit state
// and an L = 10 + KV bit window.  Window p = stream bits [KV p, KV p + L) (tail-biting: the 64 KV-bit stream is circular).
// Every window is decoded by a computed code (no table anywhere in the decoder):
//   CODE c2  TQT's hash: x = (w HA + HB) << (32 - L), rotl16, two LCG steps, mask/xor -> two FP16 halves per word,
//            FP16x2 RNE add -> 2 FP16 weights (L = 18, KV = 8 is exactly CHB1 v3 Codec 4 / tqt-c2-v1)
//   CODE g4  Irwin-Hall byte sums (QTIP "1MAD"-style): the same two mixed words z, z2; each weight = (sum of the 4 bytes
//            - 510) * 2^-7 (integers, exact), a near-Gaussian bounded code
// Block = 8 KV code bytes + one FP16 scale (TQT-CLAMP-1: finite, <= 0x7BFF) -> KV / 2 + 0.125 bits per weight:
//   KV 4 -> 2.125 bpw, KV 5 -> 2.625 bpw, KV 6 -> 3.125 bpw, KV 8 -> 4.125 bpw (the TQT reference point).
// Optional rotation (default on, as TQT): plain = D H rot / sqrt(128) in warp lane order (7 butterfly stages).
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#define SUB4_HD __host__ __device__ __forceinline__
#else
#include <cmath>
#include <cstring>
#define SUB4_HD inline
#endif

namespace sub4 {

enum Code : int { kC2 = 0, kG4 = 1 };

template <int KV>
struct Rate {
    static_assert(KV >= 2 && KV <= 8, "KV new bits per 2-weight step");
    static constexpr int L = 10 + KV;                       // window bits (state 10 + new KV)
    static constexpr uint32_t words_per_block = 2 * KV;     // 64 steps * KV bits / 32
    static constexpr uint32_t bytes_per_block = 8 * KV;
    static constexpr uint32_t hmul = 0x9E3779B1u << (32 - L);  // (w * HA + HB) << (32 - L), mod 2^32
    static constexpr uint32_t hadd = 0x7F4A7C15u << (32 - L);
};

inline constexpr float kInvSqrt128 = 0.08838834764831845f;  // tqLLM / CHB1 v3 literal
inline constexpr uint32_t kS1[4] = {0xE46A0359u, 0x42F85949u, 0xA4C63BBBu, 0x49F250A9u};

// ------------------------------------------------------------------------------------------ primitives
SUB4_HD float fadd(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}
SUB4_HD float fsub(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}
SUB4_HD float fmul(float a, float b) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}
SUB4_HD float ffma(float a, float b, float c) {
#if defined(__CUDA_ARCH__)
    return __fmaf_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}
SUB4_HD uint32_t funnel_r(uint32_t lo, uint32_t hi, uint32_t sh) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_r(lo, hi, sh);
#else
    return (uint32_t) (((((uint64_t) hi) << 32) | (uint64_t) lo) >> (sh & 31u));
#endif
}
SUB4_HD uint32_t rotl16(uint32_t x) {
#if defined(__CUDA_ARCH__)
    return __funnelshift_l(x, x, 16);
#else
    return (x << 16) | (x >> 16);
#endif
}

#if !defined(__CUDA_ARCH__)
inline float f16_to_f32_host(uint16_t h) {  // exact
    const int e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) v = std::ldexp((float) m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp((float) (1024 + m), e - 25);
    return (h & 0x8000u) ? -v : v;
}
inline uint16_t f16_add_host(uint16_t a, uint16_t b) {  // IEEE binary16 a + b, RNE (finite inputs)
    const double s = (double) f16_to_f32_host(a) + (double) f16_to_f32_host(b);  // exact
    if (s == 0.0) return (uint16_t) ((a & b & 0x8000u) ? 0x8000u : 0u);
    const uint16_t sign = std::signbit(s) ? 0x8000u : 0u;
    const double m = std::fabs(s);
    if (m >= 65520.0) return (uint16_t) (sign | 0x7C00u);
    int e2 = 0;
    (void) std::frexp(m, &e2);
    int e = e2 - 1;
    if (e < -14) return (uint16_t) (sign | (uint16_t) std::nearbyint(std::ldexp(m, 24)));
    double q = std::nearbyint(std::ldexp(m, 10 - e));
    if (q == 2048.0) { q = 1024.0; ++e; }
    if (e > 15) return (uint16_t) (sign | 0x7C00u);
    return (uint16_t) (sign | (uint16_t) ((e + 15) << 10) | (uint16_t) (q - 1024.0));
}
#endif

SUB4_HD uint32_t hadd2(uint32_t a, uint32_t b) {  // add.rn.f16x2
#if defined(__CUDA_ARCH__)
    uint32_t r;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
#else
    return (uint32_t) f16_add_host((uint16_t) (a & 0xFFFFu), (uint16_t) (b & 0xFFFFu)) |
           ((uint32_t) f16_add_host((uint16_t) (a >> 16), (uint16_t) (b >> 16)) << 16);
#endif
}
SUB4_HD float h2f(uint32_t h) {  // cvt.f32.f16 (exact)
#if defined(__CUDA_ARCH__)
    return __half2float(__ushort_as_half((unsigned short) (h & 0xFFFFu)));
#else
    return f16_to_f32_host((uint16_t) (h & 0xFFFFu));
#endif
}

// ------------------------------------------------------------------------------------------ the codes
/// The two mixed words of a window.  Only the low L bits of v matter: v * (HA << (32 - L)) drops bits >= L.
template <int KV>
SUB4_HD void mix(uint32_t v, uint32_t& z, uint32_t& z2) {
    const uint32_t x = v * Rate<KV>::hmul + Rate<KV>::hadd;
    const uint32_t y = rotl16(x);
    z = y * 0x2C1B3C6Du + 0x9E3779B9u;
    z2 = z * 0x297A2D39u + 0x7F4A7C15u;
}

/// Sum of the 4 bytes of z (0 .. 1020): two masked adds + one fold.
SUB4_HD int bytesum(uint32_t z) {
    const uint32_t t = (z & 0x00FF00FFu) + ((z >> 8) & 0x00FF00FFu);
    return (int) ((t & 0xFFFFu) + (t >> 16));
}

/// Unscaled code values of window v (bits >= L ignored): c2 -> two FP16 values; g4 -> (bytesum - 510) * 2^-7.
template <int KV, int CODE>
SUB4_HD void window_values(uint32_t v, float& a, float& b) {
    uint32_t z, z2;
    mix<KV>(v, z, z2);
    if constexpr (CODE == kC2) {
        const uint32_t p = hadd2((z & 0x8FFF8FFFu) ^ 0x3B603B60u, (z2 & 0x8FFF8FFFu) ^ 0x3B603B60u);
        a = h2f(p);
        b = h2f(p >> 16);
    } else {
        a = fmul((float) (bytesum(z) - 510), 0.0078125f);   // exact (10-bit integer * 2^-7)
        b = fmul((float) (bytesum(z2) - 510), 0.0078125f);
    }
}

// ------------------------------------------------------------------------------------------ the lane schedule
/// Lane l of a block decodes steps 2l and 2l+1 (weights 4l .. 4l+3) from the 32 stream bits starting at bit 2 l KV.
template <int KV>
SUB4_HD uint32_t lane_bits(const uint32_t* W /* 2 KV words of one block */, int lane) {
    const uint32_t b0 = 2u * (uint32_t) lane * KV;
    const uint32_t q = b0 >> 5;
    const uint32_t q1 = (q + 1u == Rate<KV>::words_per_block) ? 0u : q + 1u;  // tail-biting wrap
    return funnel_r(W[q], W[q1], b0 & 31u);
}

/// Scaled rotated-basis values of weights 4l .. 4l+3 (products exact in binary32).
template <int KV, int CODE>
SUB4_HD void lane_values(uint32_t E, float s, float (&v)[4]) {
    float a, b, c, d;
    window_values<KV, CODE>(E, a, b);
    window_values<KV, CODE>(E >> KV, c, d);
    v[0] = fmul(a, s);
    v[1] = fmul(b, s);
    v[2] = fmul(c, s);
    v[3] = fmul(d, s);
}

SUB4_HD void inlane(float (&v)[4]) {
    const float a0 = fadd(v[0], v[1]), a1 = fsub(v[0], v[1]);
    const float a2 = fadd(v[2], v[3]), a3 = fsub(v[2], v[3]);
    v[0] = fadd(a0, a2);
    v[2] = fsub(a0, a2);
    v[1] = fadd(a1, a3);
    v[3] = fsub(a1, a3);
}
SUB4_HD float stage_sign(int lane, int m) { return ((lane >> m) & 1) ? -1.0f : 1.0f; }
/// butterfly stage: lower lane own + partner, upper lane partner - own, as one FFMA (== add / sub bit for bit)
SUB4_HD float xstage(float own, float partner, float sgn) { return ffma(own, sgn, partner); }
SUB4_HD uint32_t s1_word(int q) {
    return q == 0 ? 0xE46A0359u : (q == 1 ? 0x42F85949u : (q == 2 ? 0xA4C63BBBu : 0x49F250A9u));
}
SUB4_HD void finish_consts(int lane, float (&cs)[4]) {
    const uint32_t sw = s1_word(lane >> 3), sb = (uint32_t) (4 * lane) & 31u;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int j = 0; j < 4; ++j) cs[j] = ((sw >> (sb + (uint32_t) j)) & 1u) ? -kInvSqrt128 : kInvSqrt128;
}

/// BF16 RNE (identical to CHB1 v2 f32_to_bf16_rne).
SUB4_HD uint16_t bf16_rne(float f) {
#if defined(__CUDA_ARCH__)
    const uint32_t u = __float_as_uint(f);
#else
    uint32_t u;
    std::memcpy(&u, &f, 4);
#endif
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return (uint16_t) ((u >> 16) | 0x0040u);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

}  // namespace sub4
