// tqt_fused_core.hpp - the fused TQT-c2 GEMV (y = W x, W in TQT-c2 2.125 / 2.625 / 3.125 / 4.125 bpw), as ONE
// __host__ __device__ source for the CUDA kernels (src/tqt_sub4_fused_gemv.cu) and their CPU emulation (tests/).
//
// Orthogonal duality (proved exactly in tests/test_duality_exact.py on the decoder that exists):
//   the decoder emits  plain = c * D H r   (r = code * s exact in FP32, H = Sylvester Hadamard 128 = H^T, D = S1 signs,
//   c = 0.08838834764831845f), so  dot(plain_block, x_block) = dot(r, c * H D x_block) = s * dot(code, x_rot).
//   x_rot = c * H D x is computed ONCE per input vector (binary64, then rounded), and the weight loop only hashes
//   windows into code values and multiply-accumulates: no butterfly, no store of decoded weights.
// Two weight loops, both table-free (the c2 hash: 6 integer ops + 1 add.rn.f16x2 per 2 weights):
//   FMA  (CUDA cores)  lane l of a warp takes windows 2l, 2l+1 of a block (4 weights) as in the decode kernel; FP32
//                      x_rot; per block  part = c0 x0 + c1 x1 + c2 x2 + c3 x3 (FMUL + 3 FFMA), acc += s * part (FFMA);
//                      deterministic, so the CPU emulation predicts the GPU result bit for bit.
//   TC   (tensor cores) the c2 hash's FP16x2 result IS an mma.m16n8k16 A-fragment register: lane (g, t) of a 16-row
//                      tile takes windows 16t .. 16t+15 of rows g and g+8; per k-chunk kk the k-slot pair (2t, 2t+1)
//                      is window 16t + 2kk and (2t+8, 2t+9) is window 16t + 2kk + 1.  B = x_rot as an exact-ish FP16
//                      hi + lo split (scaled per block by sigma = 2^(14 - floor(log2 max|x_rot|))), 8 columns =
//                      4 tokens x {hi, lo}: batch 4 costs what batch 1 costs.  D (FP32): c0 + c1 = token t, row g.
#pragma once

#include "tqt_sub4_enc_core.hpp"  // the encoder core (+ tqt_sub4_core.hpp): c2_pair_x, d2h_rne, h2d, d_*

namespace sub4f {

using sub4::fadd;
using sub4::ffma;
using sub4::fmul;
using sub4::h2f;
using sub4::Rate;

constexpr int kBlk = 128;
constexpr float kC = 0.08838834764831845f;  // the decoder's 1/sqrt(128) (FP32)

/// FP16x2 code pair of window bits v (bits >= L ignored)
template <int KV>
SUB4_HD uint32_t c2_pair(uint32_t v) {
    return sub4enc::c2_pair_x(v * Rate<KV>::hmul + Rate<KV>::hadd);
}

/// the same pair with each (z & 0x8FFF8FFF) ^ 0x3B603B60 as ONE lop3 (LUT 0x6A = (a & b) ^ c) on the device: the two
/// constants arrive as kernel parameters (hm, hx), which ptxas cannot split into two immediate-form LOP3s
template <int KV>
SUB4_HD uint32_t c2_pair_r(uint32_t v, uint32_t hm, uint32_t hx) {
#if defined(__CUDA_ARCH__)
    const uint32_t x = v * Rate<KV>::hmul + Rate<KV>::hadd;
    const uint32_t y = __funnelshift_l(x, x, 16);
    const uint32_t z = y * 0x2C1B3C6Du + 0x9E3779B9u;
    const uint32_t z2 = z * 0x297A2D39u + 0x7F4A7C15u;
    uint32_t h1, h2, r;
    asm("lop3.b32 %0, %1, %2, %3, 0x6A;" : "=r"(h1) : "r"(z), "r"(hm), "r"(hx));
    asm("lop3.b32 %0, %1, %2, %3, 0x6A;" : "=r"(h2) : "r"(z2), "r"(hm), "r"(hx));
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(h1), "r"(h2));
    return r;
#else
    (void) hm;
    (void) hx;
    return c2_pair<KV>(v);
#endif
}
constexpr uint32_t kHMask = 0x8FFF8FFFu, kHXor = 0x3B603B60u;

// ------------------------------------------------------------------------------------------ FMA path (lane = 4 weights)
template <int KV>
struct FmaLane {
    int q0, q1;
    uint32_t sh;
    SUB4_HD explicit FmaLane(int lane) {
        const int b0 = 2 * lane * KV;
        q0 = b0 >> 5;
        q1 = (q0 + 1 == 2 * KV) ? 0 : q0 + 1;  // tail-biting wrap
        sh = (uint32_t) b0 & 31u;
    }
};
/// unscaled code values of weights 4l .. 4l+3 from the lane's 32 stream bits E
template <int KV>
SUB4_HD void fma_codes(uint32_t E, float (&c)[4], uint32_t hm = kHMask, uint32_t hx = kHXor) {
    const uint32_t p0 = c2_pair_r<KV>(E, hm, hx), p1 = c2_pair_r<KV>(E >> KV, hm, hx);
    c[0] = h2f(p0);
    c[1] = h2f(p0 >> 16);
    c[2] = h2f(p1);
    c[3] = h2f(p1 >> 16);
}
/// block partial of one lane and one token, fixed order: ((c0 x0 + c1 x1) + c2 x2) + c3 x3 as FMUL + 3 FFMA
SUB4_HD float fma_part(const float (&c)[4], float x0, float x1, float x2, float x3) {
    float p = fmul(c[0], x0);
    p = ffma(c[1], x1, p);
    p = ffma(c[2], x2, p);
    return ffma(c[3], x3, p);
}

// ------------------------------------------------------------------------------------------ TC path (lane (g, t))
template <int KV>
struct TcLane {
    static constexpr int NW = ((15 * KV) >> 5) + 2;          // aligned words covering windows 0..15 of the lane
    static constexpr int NRAW = NW + ((KV & 1) ? 1 : 0);      // raw words to load (odd KV: shifted by 16 bits)
    SUB4_HD static int base(int t) { return (16 * KV * t) >> 5; }
    SUB4_HD static uint32_t off0(int t) { return (uint32_t) (16 * KV * t) & 31u; }  // 0, or 16 for odd KV and odd t
    SUB4_HD static int raw_index(int t, int i) { return (base(t) + i) % (2 * KV); }  // tail-biting wrap
};
/// the lane's aligned words from its raw words (shift by off0 for odd KV)
template <int KV>
SUB4_HD void tc_align(const uint32_t (&raw)[TcLane<KV>::NRAW], uint32_t off0, uint32_t (&w)[TcLane<KV>::NW]) {
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
    for (int i = 0; i < TcLane<KV>::NW; ++i) {
        if constexpr (KV & 1) w[i] = sub4::funnel_r(raw[i], raw[i + 1], off0);
        else w[i] = raw[i];
    }
}
/// window m (0..15) of the lane = stream bits [KV (16 t + m), +L)
template <int KV>
SUB4_HD uint32_t tc_window(const uint32_t (&w)[TcLane<KV>::NW], int m) {
    const int b = KV * m;
    return sub4::funnel_r(w[b >> 5], w[(b >> 5) + 1], (uint32_t) (b & 31));
}

// ------------------------------------------------------------------------------------------ x rotation (binary64)
/// one 128-element input block: xr = c * H D x in binary64, H as the encoder's rot128 butterflies (len 1 .. 64);
/// per element the same operations on GPU (64 threads per stage) and CPU.
inline void rotate_block_host(const float* x, double* v) {
    for (int i = 0; i < kBlk; ++i) v[i] = sub4enc::sign_neg(i) ? -(double) x[i] : (double) x[i];
    for (int len = 1; len < kBlk; len <<= 1)
        for (int t = 0; t < kBlk / 2; ++t) {
            const int k = (t / len) * 2 * len + (t % len);
            const double a = v[k], b = v[k + len];
            v[k] = sub4enc::d_add(a, b);
            v[k + len] = sub4enc::d_sub(a, b);
        }
    for (int i = 0; i < kBlk; ++i) v[i] = sub4enc::d_mul(v[i], (double) kC);
}
/// per-block scale for the TC split: e = floor(log2 max|xr|) clamped to [-100, 100] (0 for an all-zero block);
/// sigma = 2^(14 - e) (exact), isig = 2^(e - 14) as FP32 (exact)
SUB4_HD int block_exp(double maxabs) {
    if (!(maxabs > 0.0)) return 0;
    int e = (int) ((sub4enc::d2u(maxabs) >> 52) & 0x7FF) - 1023;  // normal doubles only (|x| >= 2^-1022)
    return e < -100 ? -100 : (e > 100 ? 100 : e);
}
SUB4_HD double pow2d(int k) { return sub4enc::u2d((uint64_t) (k + 1023) << 52); }
SUB4_HD float pow2f(int k) {
#if defined(__CUDA_ARCH__)
    return __int_as_float((k + 127) << 23);
#else
    const uint32_t u = (uint32_t) (k + 127) << 23;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
#endif
}
/// FP16 hi / lo of sigma * xr (both exact RNE of binary64 values; hi + lo = sigma xr to ~2^-22 relative)
SUB4_HD void split_hilo(double xr, double sigma, uint16_t& hi, uint16_t& lo) {
    const double y = sub4enc::d_mul(xr, sigma);
    hi = sub4enc::d2h_rne(y);
    lo = sub4enc::d2h_rne(sub4enc::d_sub(y, sub4enc::h2d(hi)));
}

/// SiLU(g) * u (the MoE activation before the down projection), FP32
SUB4_HD float silu_mul(float g, float u) {
#if defined(__CUDA_ARCH__)
    return __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), u);
#else
    return (g / (1.0f + std::exp(-g))) * u;
#endif
}

}  // namespace sub4f
