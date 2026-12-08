// tqt_fgemv2.cu - r2 ("lean") fused TQT-c2 tensor-core GEMV + rotation with fragment-order B (tqt_fgemv2_abi.hpp).
// Same arithmetic as r1 (vendor/fused-r1/src/tqt_sub4_fused_gemv.cu fused_tc_kernel / rotate_kernel), new memory
// path (include/tqt_fgemv2_core.hpp): coalesced staging of codes + scales per 16-row x 4-block group into padded SMEM,
// fragment-order B loads, <= 64 registers.  No __constant__ data, no lookup table, no local memory, no atomics.
#include "tqt_fgemv2_abi.hpp"

#include "gpu_guard.hpp"
#include "tqt_fgemv2_core.hpp"

#include <cuda_runtime.h>

#include <cstdio>

namespace {

using namespace sub4f2;
constexpr unsigned kFull = 0xFFFFFFFFu;

// ------------------------------------------------------------------------------------------ rotation (r1 + fragment order)
__global__ void __launch_bounds__(128) rotate2_kernel(const TqtRotItem* __restrict__ items, int cols, int ntok, int act, float cf) {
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
    it.xb[xbf_index(cb, 2 * tok, i)] = hi;
    it.xb[xbf_index(cb, 2 * tok + 1, i)] = lo;
    if (i == 0) it.isig[(size_t) tok * nbc + cb] = live ? pow2f(e - 14) : 0.0f;
}

// ------------------------------------------------------------------------------------------ staged TC GEMV
__device__ __forceinline__ void mma_16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                          uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a2), "r"(a3), "r"(b1));
#endif
}

template <int KV>
__global__ void __launch_bounds__(32 * kGroup, 8) fgemv2_tc_kernel(const TqtGemvJob* __restrict__ jobs, int rows, int cols, int ntok,
                                                                   uint32_t hm, uint32_t hx) {
    using S = Stage<KV>;
    using TL = TcLane<KV>;
    __shared__ __align__(16) uint32_t stage[S::WORDS];
    __shared__ __align__(8) uint16_t ssc[kTileRows][kGroup];
    __shared__ float red[kGroup][32][2];
    const TqtGemvJob J = jobs[blockIdx.y];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    const int nbc = cols / kBlk, ngroups = nbc / kGroup;
    const uint8_t* tbase = J.codes + (size_t) blockIdx.x * kTileRows * nbc * (8 * KV);  // the tile's first row
    const uint16_t* sbase = J.scales + (size_t) blockIdx.x * kTileRows * nbc;
    const uint32_t off0 = TL::off0(t);
    // All addresses are formed once, outside the group loop (per-group 64-bit address arithmetic cost ~10 instructions
    // per block and lane, and on sm_120 NVVM folded it into dp2a, an opcode TensorLean does not parse):
    //   sp[i]  = this lane's code word i in row g of the stage (row g + 8 = sp[i] + 8 P: an immediate offset)
    //   gsrc[s], sdst[s] = global source (group 0) and stage destination of prefetch slot s; group j adds 32 KV bytes
    // g * P as an explicit mul.lo: otherwise NVVM (sm_120) evaluates g * P + warp * 2 KV as one dp2a, which TensorLean
    // does not parse
    uint32_t gP;
    asm("mul.lo.u32 %0, %1, %2;" : "=r"(gP) : "r"((uint32_t) g), "r"((uint32_t) S::P));
    const uint32_t* sp[TL::NRAW];
#pragma unroll
    for (int i = 0; i < TL::NRAW; ++i) sp[i] = stage + gP + warp * (2 * KV) + TL::raw_index(t, i);
    const uint4* gsrc[S::PF];
    uint32_t* sdst[S::PF];
#pragma unroll
    for (int s = 0; s < S::PF; ++s) {
        const int q = tid + 128 * s, qq = q < S::U4 ? q : 0;
        const int r = qq / (2 * KV), u = qq % (2 * KV);
        gsrc[s] = reinterpret_cast<const uint4*>(tbase + (size_t) r * nbc * (8 * KV)) + u;
        sdst[s] = stage + r * S::P + 4 * u;
    }
    const uint2* ssrc = reinterpret_cast<const uint2*>(sbase + (size_t) (tid < kTileRows ? tid : 0) * nbc);
    uint4 pf[S::PF];
    uint2 pfs = make_uint2(0u, 0u);
    auto fetch = [&](int j) {  // group j: 16 row segments of 4 blocks (contiguous per row), coalesced 16-byte loads
#pragma unroll
        for (int s = 0; s < S::PF; ++s)
            if (tid + 128 * s < S::U4) pf[s] = __ldg(gsrc[s] + (size_t) j * (2 * KV));  // 4 blocks = 32 KV bytes = 2 KV vectors
        if (tid < kTileRows) pfs = __ldg(ssrc + j);
    };
    fetch(0);
    float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll 1
    for (int j = 0; j < ngroups; ++j) {
        if (j) __syncthreads();  // every warp is done with group j - 1
#pragma unroll
        for (int s = 0; s < S::PF; ++s) {
            if (tid + 128 * s < S::U4) {
                uint32_t* d = sdst[s];
                if constexpr (S::VEC_STS) {
                    *reinterpret_cast<uint4*>(d) = pf[s];
                } else {
                    d[0] = pf[s].x; d[1] = pf[s].y; d[2] = pf[s].z; d[3] = pf[s].w;
                }
            }
        }
        if (tid < kTileRows) *reinterpret_cast<uint2*>(&ssc[tid][0]) = pfs;
        __syncthreads();
        if (j + 1 < ngroups) fetch(j + 1);  // in flight while this group is computed
        const int cb = kGroup * j + warp;
        uint32_t bf[16];
        const uint4* xb4 = reinterpret_cast<const uint4*>(J.xb) + (size_t) cb * 4 * 32 + lane;  // fragment order
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 q = __ldg(xb4 + k * 32);
            bf[4 * k] = q.x; bf[4 * k + 1] = q.y; bf[4 * k + 2] = q.z; bf[4 * k + 3] = q.w;
        }
        uint32_t raw0[TL::NRAW], raw1[TL::NRAW], w0[TL::NW], w1[TL::NW];
#pragma unroll
        for (int i = 0; i < TL::NRAW; ++i) {
            raw0[i] = sp[i][0];
            raw1[i] = sp[i][8 * S::P];
        }
        tc_align<KV>(raw0, off0, w0);
        tc_align<KV>(raw1, off0, w1);
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const uint32_t a0 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk), hm, hx);
            const uint32_t a1 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk), hm, hx);
            const uint32_t a2 = c2_pair_r<KV>(tc_window<KV>(w0, 2 * kk + 1), hm, hx);
            const uint32_t a3 = c2_pair_r<KV>(tc_window<KV>(w1, 2 * kk + 1), hm, hx);
            mma_16816(d, a0, a1, a2, a3, bf[2 * kk], bf[2 * kk + 1]);
        }
        const float is = __ldg(J.isig + (size_t) t * nbc + cb);
        const float s0 = h2f(ssc[g][warp]), s1 = h2f(ssc[g + 8][warp]);
        acc0 = ffma(fmul(s0, is), fadd(d[0], d[1]), acc0);
        acc1 = ffma(fmul(s1, is), fadd(d[2], d[3]), acc1);
    }
    red[warp][lane][0] = acc0;
    red[warp][lane][1] = acc1;
    __syncthreads();
    if (warp == 0 && t < ntok) {
        float y0 = red[0][lane][0], y1 = red[0][lane][1];
#pragma unroll
        for (int w = 1; w < kGroup; ++w) {
            y0 = fadd(y0, red[w][lane][0]);
            y1 = fadd(y1, red[w][lane][1]);
        }
        const int r0 = blockIdx.x * kTileRows + g;
        J.y[(size_t) t * rows + r0] = y0;
        J.y[(size_t) t * rows + r0 + 8] = y1;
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
int last_err(char* err, int errlen, const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return TQT_FUSED_OK;
    set_err(err, errlen, what, cudaGetErrorString(e));
    return TQT_FUSED_CUDA_ERROR;
}

}  // namespace

extern "C" int tqt_fgemv2_rotate_cuda(const TqtRotItem* d_items, int nitems, int cols, int ntok, int act, void* stream,
                                      char* err, int errlen) {
    if (refused(err, errlen)) return TQT_FUSED_REFUSED;
    if (!d_items || nitems < 1 || nitems > 65535 || cols < kBlk || cols % kBlk || ntok < 1 || ntok > 4 || (act != 0 && act != 1)) {
        set_err(err, errlen, "bad argument (cols % 128 == 0, ntok 1..4, act 0/1)");
        return TQT_FUSED_BAD_ARG;
    }
    rotate2_kernel<<<dim3(cols / kBlk, 4, nitems), kBlk, 0, (cudaStream_t) stream>>>(d_items, cols, ntok, act, kC);
    return last_err(err, errlen, "rotate2_kernel: ");
}

extern "C" int tqt_fgemv2_tc_cuda(int kv, const TqtGemvJob* d_jobs, int njobs, int rows, int cols, int ntok, void* stream,
                                  char* err, int errlen) {
    if (refused(err, errlen)) return TQT_FUSED_REFUSED;
    if (!d_jobs || njobs < 1 || njobs > 65535 || rows < kTileRows || rows % kTileRows || cols < 512 || cols % 512 || ntok < 1 || ntok > 4) {
        set_err(err, errlen, "bad argument (rows % 16 == 0, cols % 512 == 0, ntok 1..4)");
        return TQT_FUSED_BAD_ARG;
    }
    const dim3 grid((unsigned) (rows / kTileRows), (unsigned) njobs);
    const auto st = (cudaStream_t) stream;
    switch (kv) {
        case 4: fgemv2_tc_kernel<4><<<grid, 32 * kGroup, 0, st>>>(d_jobs, rows, cols, ntok, kHMask, kHXor); break;
        case 5: fgemv2_tc_kernel<5><<<grid, 32 * kGroup, 0, st>>>(d_jobs, rows, cols, ntok, kHMask, kHXor); break;
        case 6: fgemv2_tc_kernel<6><<<grid, 32 * kGroup, 0, st>>>(d_jobs, rows, cols, ntok, kHMask, kHXor); break;
        case 8: fgemv2_tc_kernel<8><<<grid, 32 * kGroup, 0, st>>>(d_jobs, rows, cols, ntok, kHMask, kHXor); break;
        default: set_err(err, errlen, "bad kv (4, 5, 6, 8)"); return TQT_FUSED_BAD_ARG;
    }
    return last_err(err, errlen, "fgemv2_tc_kernel: ");
}

extern "C" const char* tqt_fgemv2_abi_version(void) { return "tqt-fgemv2-abi-1"; }
