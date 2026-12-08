// tqt_sub4_encode.cu - bit-exact GPU Viterbi encoders for TQT-c2-2.125 / 2.625 / 3.125 (KV = 4 / 5 / 6) + the C ABI
// (include/tqt_sub4_encode_abi.hpp).
//
// One CTA of 1024 threads per 128-weight block, one trellis state per thread; every step evaluates all
// 1024 x 2^KV edges with sub4enc::acs (include/tqt_sub4_enc_core.hpp, the same source the CPU self-test runs in this
// schedule).  Pass 1 (all start states) keeps only the minimum (FMNMX); pass 2 (from the first best end state) also
// the first argmin, stored as KV warp-ballot bit-planes per step in shared memory; thread 0 traces back; warp 0
// decodes with the decode kernel's lane functions; the plain-basis SSE is summed in binary64 in element order.
// Result: the reference encode_block<KV, c2>(w, rot, n_cand) bit for bit (codes, FP16 scale, SSE, path cost).
// No __constant__ table, no local memory, no global scratch: per CTA 8 KiB x KV (bit-planes) + ~12.6 KiB of SMEM.
#include "tqt_sub4_encode_abi.hpp"

#include "gpu_guard.hpp"
#include "tqt_sub4_enc_core.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>

extern "C" int sub4_decode_cuda(int kv, int code, int out_kind, const uint8_t* d_codes, const uint16_t* d_scales,
                                uint32_t n_blocks, void* d_out, void* stream);  // csrc/tqt_sub4_decode.cu

namespace {

using namespace sub4enc;
constexpr unsigned kFull = 0xFFFFFFFFu;

/// 64 trellis steps of one pass.  Costs start in cost[0] and end in cost[0]; `best` = this thread's final cost.
/// The window cache is rebuilt per pass (2^KV mixes) so that it is not live through the binary64 phases.
template <int KV, int NF, int NH, bool BP>
__device__ __forceinline__ void run_pass(int lane, int warp, int ns, int pb, float (*cost)[kPadN], const float* tgt,
                                         uint32_t* bp, const uint32_t* zero, float& best) {
    WinCache<KV, NF, NH> wc;
    wc.init(ns);
    int arg = 0;
#pragma unroll 1
    for (int p = 0; p < kSteps; ++p) {
        const float2 t = reinterpret_cast<const float2*>(tgt)[p];
        wc.fence(*(const volatile uint32_t*) zero);
        acs<KV, NF, NH, BP>(cost[p & 1] + pad(pb), wc, t.x, t.y, best, arg);
        cost[(p & 1) ^ 1][pad(ns)] = best;
        if constexpr (BP) {
            uint32_t mine = 0;
#pragma unroll
            for (int j = 0; j < KV; ++j) {
                const uint32_t b = __ballot_sync(kFull, (arg >> j) & 1);
                if (lane == j) mine = b;
            }
            if (lane < KV) bp[(p * KV + lane) * 32 + warp] = mine;
        }
        __syncthreads();
    }
}

template <int KV, int VARIANT>
__global__ void __launch_bounds__(kThreads, 1)
    sub4_encode_kernel(const float* __restrict__ W, int64_t blk0, double code_rms, int n_cand, int rot,
                       uint8_t* __restrict__ codes, uint16_t* __restrict__ scales, double* __restrict__ sse_out,
                       float* __restrict__ path_out) {
#if defined(__CUDA_ARCH__)
    constexpr int AC = arch_class(__CUDA_ARCH__);
#else
    constexpr int AC = 0;
#endif
    constexpr int NF = cfg_nf(KV, VARIANT, AC), NH = cfg_nh(KV, VARIANT, AC);
    extern __shared__ uint32_t bp[];  // [64][KV][32] bit-planes of pass 2
    __shared__ float cost[2][kPadN];
    __shared__ __align__(16) float s_w[kBlock];
    __shared__ __align__(16) float s_t[kBlock];
    __shared__ double s_r[kBlock];
    __shared__ double s_q[kBlock];
    __shared__ float s_plain[kBlock];
    __shared__ float red_v[32];
    __shared__ int red_i[32];
    __shared__ uint32_t s_B[2 * KV], s_Bbest[2 * KV];
    __shared__ double s_base, s_best_sse;
    __shared__ float s_path, s_best_path;
    __shared__ uint16_t s_sh, s_best_sh;
    __shared__ int s_start;
    __shared__ uint32_t s_zero;  // 0; read each trellis step by WinCache::fence

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ns = Map<KV>::state_of(tid), pb = Map<KV>::prev_base(tid);
    const int nc = n_cand < 1 ? 1 : (n_cand > 5 ? 5 : n_cand);
    const float inf = finf();
    const int64_t blk = blk0 + (int64_t) blockIdx.x;  // one 128-weight block per CTA
    {
        // ---- rotation r = H D w / sqrt(128) in binary64 (tqt_ref rot128_double: same butterflies, same order per element)
        if (tid == 0) s_zero = 0u;
        if (tid < kBlock) {
            const float x = W[blk * kBlock + tid];
            s_w[tid] = x;
            s_r[tid] = (rot && sign_neg(tid)) ? -(double) x : (double) x;
        }
        __syncthreads();
        if (rot) {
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
        // ---- base scale: sqrt(sum r^2 / 128) / rms(code), squares in parallel, the sum in element order
        if (tid < kBlock) s_q[tid] = d_mul(s_r[tid], s_r[tid]);
        if (tid < 2 * KV) s_Bbest[tid] = 0u;
        __syncthreads();
        if (tid == 0) {
            double ss = 0.0;
            for (int i = 0; i < kBlock; ++i) ss = d_add(ss, s_q[i]);
            s_base = d_div(d_sqrt(d_div(ss, (double) kBlock)), code_rms);
            s_best_sse = (double) inf;
            s_best_sh = 0;
            s_best_path = 0.0f;
        }
        __syncthreads();
#pragma unroll 1
        for (int ci = 0; ci < nc; ++ci) {
            if (tid == 0) s_sh = scale_candidate(s_base, ci);
            if (tid < 2 * KV) s_B[tid] = 0u;
            __syncthreads();
            if (tid < kBlock) s_t[tid] = d2f(d_div(s_r[tid], h2d(s_sh)));
            cost[0][pad(ns)] = 0.0f;
            __syncthreads();
            float best;
            run_pass<KV, NF, NH, false>(lane, warp, ns, pb, cost, s_t, bp, &s_zero, best);
            // ---- first state of the minimum end cost (== std::min_element; costs are never NaN or -0)
            float v = best;
            int i = ns;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float v2 = __shfl_xor_sync(kFull, v, off);
                const int i2 = __shfl_xor_sync(kFull, i, off);
                if (amin_better(v2, i2, v, i)) { v = v2; i = i2; }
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
                    if (amin_better(v2, i2, v, i)) { v = v2; i = i2; }
                }
                if (lane == 0) s_start = i;
            }
            __syncthreads();
            const int start = s_start;
            cost[0][pad(ns)] = (ns == start) ? 0.0f : inf;
            __syncthreads();
            run_pass<KV, NF, NH, true>(lane, warp, ns, pb, cost, s_t, bp, &s_zero, best);
            if (ns == start) s_path = best;
            if (tid == 0) traceback<KV>(bp, start, s_B);
            __syncthreads();
            // ---- decode (warp 0, the decode kernel's lane schedule) and the plain-basis SSE (binary64, element order)
            if (warp == 0) {
                float vv[4];
                sub4::lane_values<KV, sub4::kC2>(sub4::lane_bits<KV>(s_B, lane), h2f(s_sh), vv);
                if (rot) {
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
#pragma unroll
                for (int j = 0; j < 4; ++j) s_plain[4 * lane + j] = vv[j];
            }
            __syncthreads();
            if (tid < kBlock) {
                const double d = d_sub((double) s_plain[tid], (double) s_w[tid]);
                s_q[tid] = d_mul(d, d);
            }
            __syncthreads();
            if (tid == 0) {
                double se = 0.0;
                for (int k = 0; k < kBlock; ++k) se = d_add(se, s_q[k]);
                if (se < s_best_sse) {  // the first candidate with the strictly smallest SSE
                    s_best_sse = se;
                    s_best_sh = s_sh;
                    s_best_path = s_path;
                    for (int k = 0; k < 2 * KV; ++k) s_Bbest[k] = s_B[k];
                }
            }
            __syncthreads();
        }
        if (tid < 8 * KV) codes[blk * (8 * KV) + tid] = (uint8_t) (s_Bbest[tid >> 2] >> (8 * (tid & 3)));
        if (tid == 0) {
            scales[blk] = s_best_sh;
            if (sse_out) sse_out[blk] = s_best_sse;
            if (path_out) path_out[blk] = s_best_path;
        }
    }
}

void set_err(char* err, int errlen, const char* m1, const char* m2 = "") {
    if (err && errlen > 0) std::snprintf(err, (size_t) errlen, "%s%s", m1, m2);
}

bool refused(char* err, int errlen) {
    static const bool r = sub4::gpu_refused();  // once per process, before any CUDA call
    if (r) set_err(err, errlen, "REFUSED: no GPU use on cpu-only host / with TQT_FORBID_GPU=1");
    return r;
}

template <int KV>
double code_rms_cached() {
    static const double r = code_rms_c2<KV>();
    return r;
}

template <int KV, int VARIANT>
int launch(int n_cand, int rot, const float* d_w, int64_t n_blocks, uint8_t* d_codes, uint16_t* d_scales, double* d_sse,
           float* d_path, int grid, cudaStream_t st, char* err, int errlen) {
    auto* k = sub4_encode_kernel<KV, VARIANT>;
    const size_t smem = (size_t) kSteps * KV * 32 * sizeof(uint32_t);
    cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    if (e != cudaSuccess) { set_err(err, errlen, "cudaFuncSetAttribute: ", cudaGetErrorString(e)); return TQT_SUB4_CUDA_ERROR; }
    const int64_t chunk = grid > 0 ? grid : (int64_t) 0x40000000;  // CTAs per launch (one block each)
    for (int64_t b0 = 0; b0 < n_blocks; b0 += chunk) {
        const int64_t g = (n_blocks - b0) < chunk ? (n_blocks - b0) : chunk;
        k<<<(unsigned) g, kThreads, smem, st>>>(d_w, b0, code_rms_cached<KV>(), n_cand, rot, d_codes, d_scales, d_sse,
                                                d_path);
        e = cudaGetLastError();
        if (e != cudaSuccess) { set_err(err, errlen, "sub4_encode_kernel launch: ", cudaGetErrorString(e)); return TQT_SUB4_CUDA_ERROR; }
    }
    return TQT_SUB4_OK;
}

}  // namespace

extern "C" int tqt_sub4_encode_cuda(int kv, int n_cand, int rot, int variant, const float* d_w, int64_t n_blocks,
                                    uint8_t* d_codes, uint16_t* d_scales, double* d_sse, float* d_path, int grid,
                                    void* stream, char* err, int errlen) {
    if (refused(err, errlen)) return TQT_SUB4_REFUSED;
    if (n_blocks < 0 || (n_blocks > 0 && (!d_w || !d_codes || !d_scales)) || n_cand < 1 || n_cand > 5 ||
        (variant != 0 && variant != 1) || grid < 0) {
        set_err(err, errlen, "bad argument (kv 4/5/6, n_cand 1..5, variant 0/1, non-null w / codes / scales)");
        return TQT_SUB4_BAD_ARG;
    }
    if (n_blocks == 0) return TQT_SUB4_OK;
    const auto st = (cudaStream_t) stream;
    const int r = rot ? 1 : 0;
    switch (kv * 2 + variant) {
        case 8: return launch<4, 0>(n_cand, r, d_w, n_blocks, d_codes, d_scales, d_sse, d_path, grid, st, err, errlen);
        case 9: return launch<4, 1>(n_cand, r, d_w, n_blocks, d_codes, d_scales, d_sse, d_path, grid, st, err, errlen);
        case 10: return launch<5, 0>(n_cand, r, d_w, n_blocks, d_codes, d_scales, d_sse, d_path, grid, st, err, errlen);
        case 11: return launch<5, 1>(n_cand, r, d_w, n_blocks, d_codes, d_scales, d_sse, d_path, grid, st, err, errlen);
        case 12: return launch<6, 0>(n_cand, r, d_w, n_blocks, d_codes, d_scales, d_sse, d_path, grid, st, err, errlen);
        case 13: return launch<6, 1>(n_cand, r, d_w, n_blocks, d_codes, d_scales, d_sse, d_path, grid, st, err, errlen);
        default: set_err(err, errlen, "bad kv (4, 5 or 6)"); return TQT_SUB4_BAD_ARG;
    }
}

extern "C" int tqt_sub4_decode_cuda(int kv, int out_bf16, const uint8_t* d_codes, const uint16_t* d_scales,
                                    int64_t n_blocks, void* d_out, void* stream, char* err, int errlen) {
    if (refused(err, errlen)) return TQT_SUB4_REFUSED;
    if ((kv != 4 && kv != 5 && kv != 6) || n_blocks < 0 || n_blocks % 8 != 0 || n_blocks > (int64_t) 0xFFFFFFF8 ||
        (((uintptr_t) d_codes | (uintptr_t) d_scales | (uintptr_t) d_out) & 15u)) {
        set_err(err, errlen, "bad argument (kv 4/5/6, n_blocks % 8 == 0, 16-byte aligned pointers)");
        return TQT_SUB4_BAD_ARG;
    }
    if (n_blocks == 0) return TQT_SUB4_OK;
    if (sub4_decode_cuda(kv, sub4::kC2, out_bf16 ? 1 : 0, d_codes, d_scales, (uint32_t) n_blocks, d_out, stream) != 0) {
        set_err(err, errlen, "sub4_decode_cuda failed: ", cudaGetErrorString(cudaGetLastError()));
        return TQT_SUB4_CUDA_ERROR;
    }
    return TQT_SUB4_OK;
}

extern "C" int tqt_sub4_bytes_per_block(int kv) { return (kv == 4 || kv == 5 || kv == 6) ? 8 * kv : -1; }

extern "C" double tqt_sub4_code_rms(int kv) {
    return kv == 4 ? code_rms_cached<4>() : (kv == 5 ? code_rms_cached<5>() : (kv == 6 ? code_rms_cached<6>() : -1.0));
}

extern "C" size_t tqt_sub4_encode_smem_bytes(int kv) {
    return (kv == 4 || kv == 5 || kv == 6) ? (size_t) kSteps * kv * 32 * sizeof(uint32_t) : 0;
}

extern "C" const char* tqt_sub4_abi_version(void) { return "tqt-sub4-encode-abi-1"; }
