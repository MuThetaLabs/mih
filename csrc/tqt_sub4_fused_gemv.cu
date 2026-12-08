// tqt_sub4_fused_gemv.cu - fused, table-free, register-decoded TQT-c2 GEMV kernels + the C ABI (tqt_fused_abi.hpp).
// The decoded weights never leave registers: HBM traffic is the codes (KV/2 + 0.125 bits per weight) plus the tiny
// input vectors.  Arithmetic and lane maps: include/tqt_fused_core.hpp (shared with the CPU emulation in tests/).
//   rotate_kernel     per (item, 128-block, token): x_rot = c H D x in binary64 (64 threads per butterfly stage),
//                     FP32 x_rot (FMA path) and the scaled FP16 hi / lo split (TC path); act = 1 applies SiLU(g) * u
//   fused_fma_kernel  CUDA cores: a warp per row, lane l = weights 4l .. 4l+3 of each block; 2 code words per lane per
//                     block, 2 hashes, FMUL + 3 FFMA per token, acc += s * part; xor-butterfly sum; deterministic;
//                     the batch (1..4 tokens) is a template parameter
//   fused_tc_kernel   tensor cores: a CTA (4 warps) per 16-row tile, warps split the 128-blocks; per block and lane
//                     2 x NRAW code words, 32 hashes -> 32 FP16x2 A registers, 8 x mma.m16n8k16 (2 x m16n8k8 on
//                     sm_75) against x_rot hi / lo of 4 tokens; per block acc += (s / sigma) * (hi + lo)
//   combine_kernel    MoE: y[t] = sum_k w[t][k] * expert_out[t][k]
// No __constant__ data, no lookup table in any memory, no local memory, no atomics.
#include "tqt_fused_abi.hpp"

#include "gpu_guard.hpp"
#include "tqt_fused_core.hpp"

#include <cuda_runtime.h>

#include <cstdio>

namespace {

using namespace sub4f;
constexpr unsigned kFull = 0xFFFFFFFFu;

// ------------------------------------------------------------------------------------------ rotation
/// cf = kC is a kernel parameter (bank 0): a binary64 literal would land in a constant bank of its own (cmem[2])
__global__ void __launch_bounds__(128) rotate_kernel(const TqtRotItem* __restrict__ items, int cols, int ntok, int act, float cf) {
    __shared__ double v[kBlk];
    __shared__ double wmax[4];
    const TqtRotItem it = items[blockIdx.z];
    const int cb = blockIdx.x, tok = blockIdx.y, i = threadIdx.x, nbc = cols / kBlk;
    const bool live = tok < ntok;
    float x = 0.0f;
    if (live) {
        const size_t e = (size_t) tok * cols + (size_t) cb * kBlk + i;
        x = act ? silu_mul(it.in[e], it.in2[e]) : it.in[e];
    }
    v[i] = sub4enc::sign_neg(i) ? -(double) x : (double) x;
    __syncthreads();
#pragma unroll 1
    for (int len = 1; len < kBlk; len <<= 1) {
        if (i < kBlk / 2) {
            const int k = (i / len) * 2 * len + (i % len);
            const double a = v[k], b = v[k + len];
            v[k] = sub4enc::d_add(a, b);
            v[k + len] = sub4enc::d_sub(a, b);
        }
        __syncthreads();
    }
    const double xr = sub4enc::d_mul(v[i], (double) cf);
    it.xr32[(size_t) tok * cols + (size_t) cb * kBlk + i] = sub4enc::d2f(xr);
    double m = fabs(xr);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) m = fmax(m, __shfl_xor_sync(kFull, m, off));
    if ((i & 31) == 0) wmax[i >> 5] = m;
    __syncthreads();
    const int e = block_exp(fmax(fmax(wmax[0], wmax[1]), fmax(wmax[2], wmax[3])));
    uint16_t hi, lo;
    split_hilo(xr, pow2d(14 - e), hi, lo);
    it.xb[((size_t) cb * 8 + 2 * tok) * kBlk + i] = hi;
    it.xb[((size_t) cb * 8 + 2 * tok + 1) * kBlk + i] = lo;
    if (i == 0) it.isig[(size_t) tok * nbc + cb] = live ? pow2f(e - 14) : 0.0f;
}

// ------------------------------------------------------------------------------------------ FMA path
template <int KV, int B>
__global__ void __launch_bounds__(256, 4) fused_fma_kernel(const TqtGemvJob* __restrict__ jobs, int rows, int cols, uint32_t hm, uint32_t hx) {
    const TqtGemvJob J = jobs[blockIdx.y];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nbc = cols / kBlk;
    const FmaLane<KV> L(lane);
    for (int row = blockIdx.x * 8 + warp; row < rows; row += gridDim.x * 8) {
        float acc[B];
#pragma unroll
        for (int b = 0; b < B; ++b) acc[b] = 0.0f;
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(J.codes) + (size_t) row * nbc * (2 * KV) + L.q0;
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(J.codes) + (size_t) row * nbc * (2 * KV) + L.q1;
        const uint16_t* ps = J.scales + (size_t) row * nbc;
        const float4* px = reinterpret_cast<const float4*>(J.xr32) + lane;  // token b, block cb: px[b * cols / 4 + 32 cb]
#pragma unroll 4
        for (int cb = 0; cb < nbc; ++cb) {
            float c[4];
            fma_codes<KV>(sub4::funnel_r(__ldg(p0), __ldg(p1), L.sh), c, hm, hx);
            const float s = h2f(__ldg(ps));
#pragma unroll
            for (int b = 0; b < B; ++b) {
                const float4 xr = __ldg(px + b * (cols / 4));
                acc[b] = ffma(s, fma_part(c, xr.x, xr.y, xr.z, xr.w), acc[b]);
            }
            p0 += 2 * KV;
            p1 += 2 * KV;
            ps += 1;
            px += kBlk / 4;
        }
#pragma unroll
        for (int b = 0; b < B; ++b) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc[b] = fadd(acc[b], __shfl_xor_sync(kFull, acc[b], off));
            if (lane == b) J.y[(size_t) b * rows + row] = acc[b];
        }
    }
}

// ------------------------------------------------------------------------------------------ TC path
__device__ __forceinline__ void mma_16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                          uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else  // sm_75: the same product as two m16n8k8 (k-slots 0..7, then 8..15)
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(b0));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a2), "r"(a3), "r"(b1));
#endif
}

constexpr int kSplit = 4;  // warps per CTA, splitting the 128-blocks of a row

template <int KV>
__global__ void __launch_bounds__(32 * kSplit) fused_tc_kernel(const TqtGemvJob* __restrict__ jobs, int rows, int cols, int ntok,
                                                                uint32_t hm, uint32_t hx) {
    __shared__ float red[kSplit][32][2];
    const TqtGemvJob J = jobs[blockIdx.y];
    using TL = TcLane<KV>;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, nbc = cols / kBlk;
    const int r0 = blockIdx.x * 16 + g, r1 = r0 + 8;
    const uint32_t off0 = TL::off0(t);
    int ridx[TL::NRAW];
#pragma unroll
    for (int i = 0; i < TL::NRAW; ++i) ridx[i] = TL::raw_index(t, i);
    const uint32_t* cw0 = reinterpret_cast<const uint32_t*>(J.codes) + (size_t) r0 * nbc * (2 * KV);
    const uint32_t* cw1 = reinterpret_cast<const uint32_t*>(J.codes) + (size_t) r1 * nbc * (2 * KV);
    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
    for (int cb = warp; cb < nbc; cb += kSplit) {
        uint32_t bf[16];  // x_rot hi / lo of column g, elements 32t .. 32t+31 of block cb
        const uint4* xb4 = reinterpret_cast<const uint4*>(J.xb + ((size_t) cb * 8 + g) * kBlk + 32 * t);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 q = __ldg(xb4 + k);
            bf[4 * k] = q.x; bf[4 * k + 1] = q.y; bf[4 * k + 2] = q.z; bf[4 * k + 3] = q.w;
        }
        uint32_t raw0[TL::NRAW], raw1[TL::NRAW], w0[TL::NW], w1[TL::NW];
#pragma unroll
        for (int i = 0; i < TL::NRAW; ++i) {
            raw0[i] = __ldg(cw0 + cb * (2 * KV) + ridx[i]);
            raw1[i] = __ldg(cw1 + cb * (2 * KV) + ridx[i]);
        }
        tc_align<KV>(raw0, off0, w0);
        tc_align<KV>(raw1, off0, w1);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const uint32_t a0 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk), hm, hx);      // row g,   k-slots 2t, 2t+1
            const uint32_t a1 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk), hm, hx);      // row g+8, k-slots 2t, 2t+1
            const uint32_t a2 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk + 1), hm, hx);  // row g,   k-slots 2t+8, 2t+9
            const uint32_t a3 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk + 1), hm, hx);  // row g+8, k-slots 2t+8, 2t+9
            mma_16816(d, a0, a1, a2, a3, bf[2 * kk], bf[2 * kk + 1]);
        }
        const float is = __ldg(J.isig + (size_t) t * nbc + cb);  // token t (0 beyond ntok)
        const float s0 = h2f(__ldg(J.scales + (size_t) r0 * nbc + cb)), s1 = h2f(__ldg(J.scales + (size_t) r1 * nbc + cb));
        acc0 = ffma(fmul(s0, is), fadd(d[0], d[1]), acc0);   // d0 / d1 = row g, columns 2t / 2t+1 = token t hi / lo
        acc1 = ffma(fmul(s1, is), fadd(d[2], d[3]), acc1);
    }
    red[warp][lane][0] = acc0;
    red[warp][lane][1] = acc1;
    __syncthreads();
    if (warp == 0 && t < ntok) {
        float y0 = red[0][lane][0], y1 = red[0][lane][1];
#pragma unroll
        for (int w = 1; w < kSplit; ++w) {
            y0 = fadd(y0, red[w][lane][0]);
            y1 = fadd(y1, red[w][lane][1]);
        }
        J.y[(size_t) t * rows + r0] = y0;
        J.y[(size_t) t * rows + r1] = y1;
    }
}

// ------------------------------------------------------------------------------------------ MoE combine
__global__ void __launch_bounds__(256) combine_kernel(const float* const* __restrict__ src, const float* __restrict__ w,
                                                       int topk, int rows, float* __restrict__ y) {
    const int t = blockIdx.y, r = blockIdx.x * 256 + threadIdx.x;
    if (r >= rows) return;
    float a = 0.0f;
    for (int k = 0; k < topk; ++k) a = ffma(__ldg(w + t * topk + k), __ldg(src[t * topk + k] + (size_t) t * rows + r), a);
    y[(size_t) t * rows + r] = a;
}

void set_err(char* err, int errlen, const char* m1, const char* m2 = "") {
    if (err && errlen > 0) std::snprintf(err, (size_t) errlen, "%s%s", m1, m2);
}
bool refused(char* err, int errlen) {
    static const bool r = sub4::gpu_refused();  // once per process, before any CUDA call
    if (r) set_err(err, errlen, "REFUSED: no GPU use on cpu-only host / with TQT_FORBID_GPU=1");
    return r;
}
int last_err(char* err, int errlen, const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return TQT_FUSED_OK;
    set_err(err, errlen, what, cudaGetErrorString(e));
    return TQT_FUSED_CUDA_ERROR;
}

template <int KV>
void launch_gemv(int path, const TqtGemvJob* jobs, int njobs, int rows, int cols, int ntok, cudaStream_t st) {
    if (path == TQT_FUSED_PATH_TC) {
        fused_tc_kernel<KV><<<dim3(rows / 16, njobs), 32 * kSplit, 0, st>>>(jobs, rows, cols, ntok, kHMask, kHXor);
    } else {
        const dim3 grid((unsigned) ((rows + 7) / 8), (unsigned) njobs);
        switch (ntok) {  // the batch is a template parameter: no per-block token guard in the weight loop
            case 1: fused_fma_kernel<KV, 1><<<grid, 256, 0, st>>>(jobs, rows, cols, kHMask, kHXor); break;
            case 2: fused_fma_kernel<KV, 2><<<grid, 256, 0, st>>>(jobs, rows, cols, kHMask, kHXor); break;
            case 3: fused_fma_kernel<KV, 3><<<grid, 256, 0, st>>>(jobs, rows, cols, kHMask, kHXor); break;
            default: fused_fma_kernel<KV, 4><<<grid, 256, 0, st>>>(jobs, rows, cols, kHMask, kHXor); break;
        }
    }
}

}  // namespace

extern "C" int tqt_fused_rotate_cuda(const TqtRotItem* d_items, int nitems, int cols, int ntok, int act, void* stream,
                                     char* err, int errlen) {
    if (refused(err, errlen)) return TQT_FUSED_REFUSED;
    if (!d_items || nitems < 1 || nitems > 65535 || cols < kBlk || cols % kBlk || ntok < 1 || ntok > 4 || (act != 0 && act != 1)) {
        set_err(err, errlen, "bad argument (cols % 128 == 0, ntok 1..4, act 0/1)");
        return TQT_FUSED_BAD_ARG;
    }
    rotate_kernel<<<dim3(cols / kBlk, 4, nitems), kBlk, 0, (cudaStream_t) stream>>>(d_items, cols, ntok, act, kC);
    return last_err(err, errlen, "rotate_kernel: ");
}

extern "C" int tqt_fused_gemv_cuda(int kv, int path, const TqtGemvJob* d_jobs, int njobs, int rows, int cols, int ntok,
                                   void* stream, char* err, int errlen) {
    if (refused(err, errlen)) return TQT_FUSED_REFUSED;
    if (!d_jobs || njobs < 1 || njobs > 65535 || rows < 16 || rows % 16 || cols < kBlk || cols % kBlk || ntok < 1 || ntok > 4 ||
        (path != TQT_FUSED_PATH_FMA && path != TQT_FUSED_PATH_TC)) {
        set_err(err, errlen, "bad argument (rows % 16 == 0, cols % 128 == 0, ntok 1..4, path 0/1)");
        return TQT_FUSED_BAD_ARG;
    }
    const auto st = (cudaStream_t) stream;
    switch (kv) {
        case 4: launch_gemv<4>(path, d_jobs, njobs, rows, cols, ntok, st); break;
        case 5: launch_gemv<5>(path, d_jobs, njobs, rows, cols, ntok, st); break;
        case 6: launch_gemv<6>(path, d_jobs, njobs, rows, cols, ntok, st); break;
        case 8: launch_gemv<8>(path, d_jobs, njobs, rows, cols, ntok, st); break;
        default: set_err(err, errlen, "bad kv (4, 5, 6, 8)"); return TQT_FUSED_BAD_ARG;
    }
    return last_err(err, errlen, "fused gemv: ");
}

extern "C" int tqt_fused_combine_cuda(const float* const* d_src, const float* d_w, int ntok, int topk, int rows, float* d_y,
                                      void* stream, char* err, int errlen) {
    if (refused(err, errlen)) return TQT_FUSED_REFUSED;
    if (!d_src || !d_w || !d_y || ntok < 1 || ntok > 4 || topk < 1 || topk > 64 || rows < 1) {
        set_err(err, errlen, "bad argument");
        return TQT_FUSED_BAD_ARG;
    }
    combine_kernel<<<dim3((unsigned) ((rows + 255) / 256), (unsigned) ntok), 256, 0, (cudaStream_t) stream>>>(d_src, d_w, topk, rows, d_y);
    return last_err(err, errlen, "combine_kernel: ");
}

extern "C" const char* tqt_fused_abi_version(void) { return "tqt-fused-gemv-abi-1"; }
