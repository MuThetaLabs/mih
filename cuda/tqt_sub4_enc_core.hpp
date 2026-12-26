// tqt_sub4_enc_core.hpp - the GPU Viterbi encoder of TQT-c2-2.125 / 2.625 / 3.125 (KV = 4 / 5 / 6), as ONE
// __host__ __device__ source: src/tqt_sub4_encode.cu calls these pieces per thread, tests/test_encode_cpu.cpp runs the
// same pieces in the kernel's schedule on the CPU and compares them with the reference encoder
// (vendor/ergo-r1/include/tqt_sub4_ref.hpp encode_block<KV, kC2>), bit for bit.
//
// Reference semantics reproduced exactly (tqt-reference, = CHB1 v3 Codec 4's encoder at KV = 8):
//   r = H D w / sqrt(128) in binary64 (or r = w without rotation); base = sqrt(sum r^2 / 128) / rms(code)
//   n_cand FP16 scales sh = RNE(base * {1.0, 0.9, 1.1, 0.8, 1.2}[ci]) (1.0 if not > 0), TQT-CLAMP-1 (> 0x7BFF -> 0x7BFF)
//   targets t = (float) (r / s); tail-biting Viterbi, 1024 states x 2^KV branches, 64 steps, 2 passes:
//     cost = (old + d0*d0) + d1*d1, d = code value - target, every operation rounded (binary32)
//     first smallest u (strict <); pass 1 from all states (cost 0), end state = first minimum; pass 2 from that state
//   decode, plain-basis SSE in binary64 (sequential sum), keep the first candidate with the strictly smallest SSE.
//
// Kernel schedule (one CTA of 1024 threads per 128-weight block, one trellis state per thread):
//   thread tid = g << KV | h owns state ns = h << (10 - KV) | g.  All states of a group g share the 2^KV predecessors
//   prev = g << KV | u (window = ns << KV | u), so a warp's cost reads are broadcasts; costs live in a padded SMEM
//   double buffer (index s + s / 32: the warp's writes hit 32 distinct banks for KV = 4, 5, 6).
//   The thread's 2^KV window values are step-invariant: the first NF are kept in registers as binary32 pairs, the next
//   NH as packed FP16x2, the rest recomputed per step (c2: 6 integer ops + 1 HADD2).
//   Back-pointers (pass 2): one warp ballot per bit of u per step -> bit-planes bp[p][j][warp] (8 KiB x KV of SMEM).
#pragma once

#include "tqt_sub4_core.hpp"  // vendor/ergo-r1/include: Rate, fadd/fsub/fmul, hadd2, h2f, lane decode functions

#include <cmath>
#include <cstdint>
#include <cstring>

namespace sub4enc {

using sub4::fadd;
using sub4::fmul;
using sub4::fsub;
using sub4::h2f;
using sub4::Rate;

constexpr int kStates = 1024, kSteps = 64, kBlock = 128, kThreads = 1024;
constexpr int kPadN = kStates + kStates / 32;  // padded cost row

SUB4_HD int pad(int s) { return s + (s >> 5); }

/// thread <-> state mapping of the kernel (a bijection on 0..1023 for every KV)
template <int KV>
struct Map {
    static constexpr int NU = 1 << KV, HSH = 10 - KV, LOWM = (1 << (10 - KV)) - 1;
    SUB4_HD static int g_of(int tid) { return tid >> KV; }
    SUB4_HD static int h_of(int tid) { return tid & (NU - 1); }
    SUB4_HD static int state_of(int tid) { return (h_of(tid) << HSH) | g_of(tid); }
    SUB4_HD static int tid_of(int s) { return ((s & LOWM) << KV) | (s >> HSH); }
    SUB4_HD static int prev_base(int tid) { return g_of(tid) << KV; }  // predecessor states prev_base | u
};

// ------------------------------------------------------------------------------------------ binary64 / binary32
SUB4_HD double d_add(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}
SUB4_HD double d_sub(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dsub_rn(a, b);
#else
    return a - b;
#endif
}
SUB4_HD double d_mul(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}
SUB4_HD double d_div(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __ddiv_rn(a, b);
#else
    return a / b;
#endif
}
SUB4_HD double d_sqrt(double a) {
#if defined(__CUDA_ARCH__)
    return __dsqrt_rn(a);
#else
    return std::sqrt(a);
#endif
}
SUB4_HD float d2f(double a) {  // binary64 -> binary32, round to nearest even
#if defined(__CUDA_ARCH__)
    return __double2float_rn(a);
#else
    return (float) a;
#endif
}
SUB4_HD uint64_t d2u(double d) {
#if defined(__CUDA_ARCH__)
    return (uint64_t) __double_as_longlong(d);
#else
    uint64_t u;
    std::memcpy(&u, &d, 8);
    return u;
#endif
}
SUB4_HD double u2d(uint64_t u) {
#if defined(__CUDA_ARCH__)
    return __longlong_as_double((long long) u);
#else
    double d;
    std::memcpy(&d, &u, 8);
    return d;
#endif
}
SUB4_HD float finf() {
#if defined(__CUDA_ARCH__)
    return __int_as_float(0x7F800000);
#else
    return INFINITY;
#endif
}
/// pass-1 minimum: the value of the strict-< first-minimum scan (operands are never -0; a NaN cost never wins)
SUB4_HD float fmin_scan(float best, float cost) {
#if defined(__CUDA_ARCH__) && !defined(SUB4_PASS1_SELECT)
    return fminf(best, cost);  // FMNMX: returns the non-NaN operand, = (cost < best ? cost : best) here
#else
    return (cost < best) ? cost : best;
#endif
}

// ------------------------------------------------------------------------------------------ FP16 <-> binary64
/// FP16 bits -> binary64, exact (== tqt_ref f16_to_double for every non-NaN input; scales are never NaN)
SUB4_HD double h2d(uint16_t h) {
    const uint64_t sign = (uint64_t) (h >> 15) << 63;
    const int e = (h >> 10) & 0x1F, m = h & 0x3FF;
    if (e == 31) return u2d(sign | 0x7FF0000000000000ull | (m ? 0x0008000000000000ull : 0ull));
    if (e == 0) {
        const double v = (double) m * 5.9604644775390625e-08;  // m * 2^-24, exact
        return (h >> 15) ? -v : v;
    }
    return u2d(sign | ((uint64_t) (e - 15 + 1023) << 52) | ((uint64_t) m << 42));
}

/// binary64 -> FP16 bits, round to nearest even, overflow -> Inf (== tqt_ref double_to_f16_rne); integer only
SUB4_HD uint16_t d2h_rne(double x) {
    const uint64_t u = d2u(x);
    const uint16_t sign = (uint16_t) ((u >> 48) & 0x8000u);
    const int e = (int) ((u >> 52) & 0x7FF);
    const uint64_t m = u & ((1ull << 52) - 1ull);
    if (e == 0x7FF) return (uint16_t) (sign | 0x7C00u | (m ? 0x200u : 0u));
    if (e == 0) return sign;  // binary64 subnormal: far below FP16's smallest subnormal
    const int exp = e - 1023;
    if (exp > 15) return (uint16_t) (sign | 0x7C00u);
    if (exp >= -14) {
        uint64_t h = ((uint64_t) (exp + 15) << 10) | (m >> 42);
        const uint64_t rem = m & ((1ull << 42) - 1ull), half = 1ull << 41;
        if (rem > half || (rem == half && (h & 1ull))) ++h;  // a carry into the exponent is correct; 0x7C00 = Inf
        return (uint16_t) (sign | (uint16_t) h);
    }
    const int sh = 52 - (exp + 24);  // value = full * 2^(exp - 52); FP16 subnormal quantum 2^-24
    if (sh > 63) return sign;
    const uint64_t full = (1ull << 52) | m;
    uint64_t q = full >> sh;
    const uint64_t rem = full & ((1ull << sh) - 1ull), half = 1ull << (sh - 1);
    if (rem > half || (rem == half && (q & 1ull))) ++q;
    return (uint16_t) (sign | (uint16_t) q);
}

/// candidate ci of n_cand: RNE(base * mult) (1.0 unless > 0), TQT-CLAMP-1
SUB4_HD uint16_t scale_candidate(double base, int ci) {
    const double mult = ci == 0 ? 1.0 : (ci == 1 ? 0.9 : (ci == 2 ? 1.1 : (ci == 3 ? 0.8 : 1.2)));
    const double v = d_mul(base, mult);
    const uint16_t h = d2h_rne(v > 0 ? v : 1.0);
    return (h & 0x7FFFu) > 0x7BFFu ? (uint16_t) 0x7BFFu : h;
}

SUB4_HD bool sign_neg(int i) { return (sub4::s1_word(i >> 5) >> (i & 31)) & 1u; }

// ------------------------------------------------------------------------------------------ the c2 code
/// premixed x of window ns << KV (window ns << KV | u has x = x0 + u * hmul, mod 2^32)
template <int KV>
SUB4_HD uint32_t x0_of_state(int ns) {
    return ((uint32_t) ns << KV) * Rate<KV>::hmul + Rate<KV>::hadd;
}
/// FP16x2 code pair from x (== sub4::window_values<KV, kC2> before the two conversions)
SUB4_HD uint32_t c2_pair_x(uint32_t x) {
    const uint32_t y = sub4::rotl16(x);
    const uint32_t z = y * 0x2C1B3C6Du + 0x9E3779B9u;
    const uint32_t z2 = z * 0x297A2D39u + 0x7F4A7C15u;
    return sub4::hadd2((z & 0x8FFF8FFFu) ^ 0x3B603B60u, (z2 & 0x8FFF8FFFu) ^ 0x3B603B60u);
}

template <int N>
struct Arr {  // fixed array that also exists for N == 0
    static constexpr int n = N > 0 ? N : 1;
};

/// The thread's window cache: NF binary32 pairs, then NH FP16x2 words (both step-invariant)
template <int KV, int NF, int NH>
struct WinCache {
    float c0[Arr<NF>::n], c1[Arr<NF>::n];
    uint32_t ch[Arr<NH>::n];
    uint32_t x0;
    SUB4_HD void init(int ns) {
        x0 = x0_of_state<KV>(ns);
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int u = 0; u < NF; ++u) {
            const uint32_t p = c2_pair_x(x0 + (uint32_t) u * Rate<KV>::hmul);
            c0[u] = h2f(p);
            c1[u] = h2f(p >> 16);
        }
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int k = 0; k < NH; ++k) ch[k] = c2_pair_x(x0 + (uint32_t) (NF + k) * Rate<KV>::hmul);
    }
    /// Once per trellis step, with z = a word re-loaded from shared memory each step (always 0): the FP16 words and
    /// x0 become loop-carried values, so ptxas cannot hoist their conversions / recomputation out of the step loop
    /// (an implicit, unbounded cache that spilled).  Values are unchanged (x ^ 0 == x); 1 LOP3 per FP16 word per step.
    SUB4_HD void fence(uint32_t z) {
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int k = 0; k < NH; ++k) ch[k] ^= z;
        x0 ^= z;
    }
};

/// Window-cache configuration: NF binary32 pairs + NH FP16x2 words per thread, the rest recomputed every step.
/// Variant 0 = the fewest SASS instructions per edge without any spill at 64 registers, per arch class (ptxas allocates
/// differently per arch; sweep in README section 3, re-checked by scripts/build_harness.sh):
///   class 0 = sm_86 / 87 / 89:     KV 4: 16 / 0, KV 5: 4 / 24, KV 6: 0 / 48
///   class 1 = sm_75 / 80:          KV 4: 16 / 0, KV 5: 4 / 24, KV 6: 0 / 40
///   class 2 = sm_120 and others:   KV 4: 16 / 0, KV 5: 4 / 16, KV 6: 0 / 20   (others: untested, the smallest caches)
/// Variant 1 recomputes every window every step (fewest registers; a fallback and a cross-check).  The kernel's symbol
/// is <KV, VARIANT>; each arch's device code picks its class from __CUDA_ARCH__, so one host launcher serves a fatbin.
SUB4_HD constexpr int arch_class(int cuda_arch) {
    return (cuda_arch == 860 || cuda_arch == 870 || cuda_arch == 890) ? 0 : ((cuda_arch == 750 || cuda_arch == 800) ? 1 : 2);
}
SUB4_HD constexpr int cfg_nf(int kv, int variant, int /*ac*/) { return variant ? 0 : (kv < 4 ? (1 << kv) : kv == 4 ? 16 : (kv == 5 ? 4 : 0)); }
SUB4_HD constexpr int cfg_nh(int kv, int variant, int ac) {
    return variant ? 0 : (kv <= 4 ? 0 : (kv == 5 ? (ac == 2 ? 16 : 24) : (ac == 0 ? 48 : (ac == 1 ? 40 : 20))));
}

/// Add-compare-select of one state over its 2^KV predecessors.  old = &cost[pad(prev_base)]: predecessor u sits at
/// old[u + u / 32].  BP = false (pass 1) keeps the minimum value only; BP = true (pass 2) also the first argmin u.
template <int KV, int NF, int NH, bool BP>
SUB4_HD void acs(const float* old, const WinCache<KV, NF, NH>& wc, float t0, float t1, float& best_out, int& arg_out) {
    constexpr int NU = 1 << KV;
    float best = finf();
    int arg = 0;
#if defined(__CUDA_ARCH__)
#pragma unroll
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
            const uint32_t p = c2_pair_x(wc.x0 + (uint32_t) u * Rate<KV>::hmul);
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

/// (v2, i2) precedes (v, i): smaller cost, then smaller state (costs are never NaN or -0: a total order)
SUB4_HD bool amin_better(float v2, int i2, float v, int i) { return v2 < v || (v2 == v && i2 < i); }

/// Traceback from end state `start` (pass-2 bit-planes bp[(p KV + j) 32 + warp], bit lane), u of step p at stream bits
/// [KV p, KV p + KV); Bw (2 KV words) must be zero.  == tqt_sub4_ref viterbi_tb's traceback.
template <int KV>
SUB4_HD void traceback(const uint32_t* bp, int start, uint32_t* Bw) {
    int s = start;
    for (int p = kSteps - 1; p >= 0; --p) {
        const int t = Map<KV>::tid_of(s), warp = t >> 5, lane = t & 31;
        int u = 0;
#if defined(__CUDA_ARCH__)
#pragma unroll
#endif
        for (int j = 0; j < KV; ++j) u |= (int) ((bp[(p * KV + j) * 32 + warp] >> lane) & 1u) << j;
        const int o = KV * p, q = o >> 5, sh = o & 31;
        Bw[q] |= (uint32_t) u << sh;
        if (sh + KV > 32) Bw[q + 1] |= (uint32_t) u >> (32 - sh);
        s = u | ((s & Map<KV>::LOWM) << KV);
    }
}

/// RMS of the c2 code over all 2^L windows, summed exactly as tqt_sub4_ref code_table (host only)
template <int KV>
inline double code_rms_c2() {
    constexpr uint32_t n = 1u << Rate<KV>::L;
    double ss = 0.0;
    for (uint32_t w = 0; w < n; ++w) {
        float a, b;
        sub4::window_values<KV, sub4::kC2>(w, a, b);
        ss += (double) a * a + (double) b * b;
    }
    return std::sqrt(ss / (2.0 * n));
}

}  // namespace sub4enc
