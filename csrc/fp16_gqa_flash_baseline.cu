// fp16_gqa_flash_baseline.cu - apples-to-apples baseline for cloud-qi2-tqt-kv-r2: GQA-grouped, 2-stage
// split-K FlashDecoding over plain FP16 or BF16 K/V, head_dim 256.
//
// It uses the SAME stage-1 kernel template (gqa_splitk_common.cuh) as tqt_kv_dual_attn_r2.cu: same
// grid (n_kv_heads * G / GQ, num_splits), 4 warps per CTA, NT = 32 / GQ token tiles, one K/V read
// per token per CTA shared by the GQ query heads, transposed warp reduction, per-tile online softmax,
// CTA merge, workspace layout, split heuristic and log-sum-exp stage-2 merge. Only the codec differs:
// a lane loads its 8 contiguous dims (one 16-byte load) instead of decoding TQT bits, and stage 2
// needs no un-rotation.
//
// Layout: q [n_q, 256] f32 (unrotated), k / v [n_kv, T, 256] fp16 or bf16, out [n_q, 256] f32.
// Build (fast math off by default):
//   nvcc -O3 -std=c++17 -arch=sm_86 -shared -Xcompiler -fPIC csrc/fp16_gqa_flash_baseline.cu -o libfp16_gqa_flash_baseline.so

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cmath>

#include "gqa_splitk_common.cuh"

namespace fp16_gqa_base {

using namespace gqa_splitk;

__device__ __forceinline__ float2 pair_to_f2(uint32_t w, __half) {
    return __half22float2(*reinterpret_cast<const __half2*>(&w));
}

__device__ __forceinline__ float2 pair_to_f2(uint32_t w, __nv_bfloat16) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w));
}

// Lane layout of the 8 owned dims: j -> dim 8 * lane + j.
template <typename Elem>
struct PlainCodec {
    struct Params {
        const float* q;   // [n_q, 256] f32
        const Elem* k;    // [n_kv, T, 256]
        const Elem* v;    // [n_kv, T, 256]
        int T;
    };

    static __device__ __forceinline__ void load_q(const Params& p, int hq, int lane, float (&q)[kDimsPerLane]) {
        const float4 a = *reinterpret_cast<const float4*>(p.q + (size_t)hq * kHeadDim + 8 * lane);
        const float4 b = *reinterpret_cast<const float4*>(p.q + (size_t)hq * kHeadDim + 8 * lane + 4);
        q[0] = a.x; q[1] = a.y; q[2] = a.z; q[3] = a.w;
        q[4] = b.x; q[5] = b.y; q[6] = b.z; q[7] = b.w;
    }

    static __device__ __forceinline__ void load8(const Elem* __restrict__ base, const Params& p, int hkv, int t,
                                                 int lane, float (&o)[kDimsPerLane]) {
        const uint4 raw = *reinterpret_cast<const uint4*>(base + ((size_t)hkv * p.T + t) * kHeadDim + 8 * lane);
        const float2 f0 = pair_to_f2(raw.x, Elem());
        const float2 f1 = pair_to_f2(raw.y, Elem());
        const float2 f2 = pair_to_f2(raw.z, Elem());
        const float2 f3 = pair_to_f2(raw.w, Elem());
        o[0] = f0.x; o[1] = f0.y; o[2] = f1.x; o[3] = f1.y;
        o[4] = f2.x; o[5] = f2.y; o[6] = f3.x; o[7] = f3.y;
    }

    static __device__ __forceinline__ void decode_k(const Params& p, int hkv, int t, int lane, float (&o)[kDimsPerLane]) {
        load8(p.k, p, hkv, t, lane, o);
    }

    static __device__ __forceinline__ void decode_v(const Params& p, int hkv, int t, int lane, float (&o)[kDimsPerLane]) {
        load8(p.v, p, hkv, t, lane, o);
    }

    static __device__ __forceinline__ float bias(const Params&, int, int) { return 0.0f; }
    static __device__ __forceinline__ bool has_lat(const Params&) { return false; }
    static __device__ __forceinline__ float v_latent(const Params&, int, int, int) { return 0.0f; }
};

// Stage 2: merge partials, normalise, write. Grid: n_q_heads, block: 32 threads.
__global__ void __launch_bounds__(32)
fp16_gqa_stage2_kernel(const Workspace ws, float* __restrict__ out, int n_q_heads, int S) {
    const int hq = blockIdx.x;
    const int lane = threadIdx.x;
    if (hq >= n_q_heads) return;
    float acc[kDimsPerLane];
    float lat, L;
    merge_partials(ws, hq, S, lane, false, acc, lat, L);
    const float inv_l = (L > 0.0f) ? (1.0f / L) : 0.0f;
    float* dst = out + (size_t)hq * kHeadDim + 8 * lane;
    *reinterpret_cast<float4*>(dst) = make_float4(acc[0] * inv_l, acc[1] * inv_l, acc[2] * inv_l, acc[3] * inv_l);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4] * inv_l, acc[5] * inv_l, acc[6] * inv_l, acc[7] * inv_l);
}

template <typename Elem, int GQ>
static cudaError_t launch_stage1(const typename PlainCodec<Elem>::Params& p, const SplitArgs& a, const Workspace& ws,
                                 int n_groups, cudaStream_t stream) {
    dim3 grid((unsigned)n_groups, (unsigned)a.num_splits);
    dim3 block(32 * kWarpsPerCta);
    splitk_stage1_kernel<PlainCodec<Elem>, GQ><<<grid, block, 0, stream>>>(p, a, ws);
    return cudaGetLastError();
}

template <typename Elem>
static cudaError_t dispatch_group(int gq, const typename PlainCodec<Elem>::Params& p, const SplitArgs& a,
                                  const Workspace& ws, int n_groups, cudaStream_t stream) {
    switch (gq) {
        case 8: return launch_stage1<Elem, 8>(p, a, ws, n_groups, stream);
        case 4: return launch_stage1<Elem, 4>(p, a, ws, n_groups, stream);
        case 2: return launch_stage1<Elem, 2>(p, a, ws, n_groups, stream);
        case 1: return launch_stage1<Elem, 1>(p, a, ws, n_groups, stream);
        default: return cudaErrorInvalidValue;
    }
}

static int device_sm_count() {
    int dev = 0;
    int sms = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return 1;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) return 1;
    return sms;
}

}  // namespace fp16_gqa_base

// =============================================================================================
// C ABI
// =============================================================================================
extern "C" int fp16_gqa_flash_select_num_splits(int n_q_heads, int n_kv_heads, int T, int num_sms) {
    return gqa_splitk::select_num_splits(n_q_heads, n_kv_heads, T, num_sms);
}

extern "C" int fp16_gqa_flash_effective_splits(int n_q_heads, int n_kv_heads, int T, int s_req, int num_sms) {
    if (n_q_heads <= 0 || n_kv_heads <= 0 || T <= 0 || (n_q_heads % n_kv_heads) != 0) return 0;
    const int gq = gqa_splitk::group_size_for(n_q_heads / n_kv_heads);
    const int s = s_req > 0 ? s_req : gqa_splitk::select_num_splits(n_q_heads, n_kv_heads, T, num_sms);
    int chunk = 0, eff = 0;
    gqa_splitk::split_layout(T, s, gq, &chunk, &eff);
    return eff;
}

extern "C" size_t fp16_gqa_flash_workspace_bytes(int n_q_heads, int num_splits) {
    return gqa_splitk::workspace_bytes(n_q_heads, num_splits, false);
}

// dtype: 0 = FP16, 1 = BF16. num_splits = 0 selects automatically.
extern "C" cudaError_t launch_fp16_gqa_flash_baseline(int dtype, const float* q, const void* k, const void* v,
                                                      float* out, int n_q_heads, int n_kv_heads, int T,
                                                      float softmax_scale, int num_splits, void* workspace,
                                                      size_t workspace_bytes, int* num_splits_used,
                                                      cudaStream_t stream) {
    using namespace gqa_splitk;
    if (dtype != 0 && dtype != 1) return cudaErrorInvalidValue;
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr || workspace == nullptr)
        return cudaErrorInvalidValue;
    if (n_q_heads <= 0 || n_kv_heads <= 0 || (n_q_heads % n_kv_heads) != 0 || T <= 0 || num_splits < 0)
        return cudaErrorInvalidValue;

    const int G = n_q_heads / n_kv_heads;
    const int gq = group_size_for(G);
    const int s_req = num_splits > 0 ? num_splits
                                     : select_num_splits(n_q_heads, n_kv_heads, T, fp16_gqa_base::device_sm_count());
    int chunk = 0, S = 0;
    split_layout(T, s_req, gq, &chunk, &S);
    if (workspace_bytes < gqa_splitk::workspace_bytes(n_q_heads, S, false)) return cudaErrorInvalidValue;
    if (num_splits_used != nullptr) *num_splits_used = S;

    const Workspace ws = carve_workspace(workspace, n_q_heads, S, false);
    SplitArgs a;
    a.T = T;
    a.G = G;
    a.chunk = chunk;
    a.num_splits = S;
    a.softmax_scale = softmax_scale;
    const int n_groups = n_kv_heads * (G / gq);

    cudaError_t err;
    if (dtype == 0) {
        fp16_gqa_base::PlainCodec<__half>::Params p{q, static_cast<const __half*>(k), static_cast<const __half*>(v), T};
        err = fp16_gqa_base::dispatch_group<__half>(gq, p, a, ws, n_groups, stream);
    } else {
        fp16_gqa_base::PlainCodec<__nv_bfloat16>::Params p{q, static_cast<const __nv_bfloat16*>(k),
                                                           static_cast<const __nv_bfloat16*>(v), T};
        err = fp16_gqa_base::dispatch_group<__nv_bfloat16>(gq, p, a, ws, n_groups, stream);
    }
    if (err != cudaSuccess) return err;
    fp16_gqa_base::fp16_gqa_stage2_kernel<<<n_q_heads, 32, 0, stream>>>(ws, out, n_q_heads, S);
    return cudaGetLastError();
}
