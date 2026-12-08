// tqt_sub4_decode.cu - TQT-sub4 warp-32 decode kernels (research prototype; compiled offline with nvcc -ptx / -cubin;
// NEVER executed on cpu-only host).  Arithmetic: include/tqt_sub4_core.hpp, shared with the CPU lane-schedule emulation
// (tests/test_sub4_cpu.cpp T3: bit-identical to the reference decoder).
//
// Layout of a decoded tensor: codes plane = n_blocks x 8 KV bytes (block b at 8 KV b), scales plane = n_blocks FP16
// (TQT-CLAMP-1: finite).  n_blocks % 8 == 0, both planes 16-byte aligned.  Output: row-major flattened weights,
// FP32 or BF16 (= TQT f32_to_bf16_rne).
// Schedule (as TQT-c2): a warp owns chunks of 8 blocks = 64 KV code bytes, loaded as 4 KV uint4 (one per
// lane) into 512 B of SMEM, plus the chunk's 8 scales as one uint4.  Per block each lane extracts the 32 stream bits
// at 2 l KV with one funnel shift (tail-biting wrap of the word index), computes 2 windows -> 4 weights (code c2 or
// g4, no table), scales them (exact), un-rotates (2 in-lane + 5 shuffle-FFMA stages, * +-1/sqrt(128)) and stores
// 16 B (FP32) / 8 B (BF16).  No __constant__, no LUT in SMEM or global memory, no local memory, no atomics.
#include "tqt_sub4_core.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace sub4 {
namespace {

constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr uint32_t kChunk = 8;
enum : int { kOutF32 = 0, kOutBf16 = 1 };

template <int KV, int CODE, int OUT>
__global__ void __launch_bounds__(kThreads)
sub4_decode_kernel(const uint8_t* __restrict__ codes, const uint16_t* __restrict__ scales, uint32_t n_blocks,
                   uint8_t* __restrict__ out) {
    __shared__ __align__(16) uint32_t stage[kWarps][kChunk * 16];  // 8 blocks x up to 16 words
    constexpr uint32_t WPB = Rate<KV>::words_per_block;            // 2 KV
    constexpr uint32_t U4 = kChunk * WPB / 4u;                     // uint4 per chunk = 4 KV
    const int lane = (int) (threadIdx.x & 31u);
    const uint32_t warp = threadIdx.x >> 5;
    uint32_t* st = stage[warp];
    float sg[5], cs[4];
#pragma unroll
    for (int m = 0; m < 5; ++m) sg[m] = stage_sign(lane, m);
    finish_consts(lane, cs);
    const uint4* c4 = reinterpret_cast<const uint4*>(codes);
    const uint4* s4 = reinterpret_cast<const uint4*>(scales);
    const uint32_t nchunks = n_blocks / kChunk;
    for (uint32_t ch = blockIdx.x * kWarps + warp; ch < nchunks; ch += gridDim.x * kWarps) {
        if ((uint32_t) lane < U4) reinterpret_cast<uint4*>(st)[lane] = __ldg(c4 + (size_t) ch * U4 + (uint32_t) lane);
        const uint4 sc = __ldg(s4 + ch);
        const uint32_t scw[4] = {sc.x, sc.y, sc.z, sc.w};
        __syncwarp();
#pragma unroll
        for (uint32_t bi = 0; bi < kChunk; ++bi) {
            float v[4];
            lane_values<KV, CODE>(lane_bits<KV>(st + bi * WPB, lane), h2f((scw[bi >> 1] >> (16u * (bi & 1u))) & 0xFFFFu), v);
            inlane(v);
#pragma unroll
            for (int m = 0; m < 5; ++m) {
#pragma unroll
                for (int j = 0; j < 4; ++j) v[j] = xstage(v[j], __shfl_xor_sync(0xffffffffu, v[j], 1 << m), sg[m]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = fmul(v[j], cs[j]);
            const uint32_t e = (ch * kChunk + bi) * 128u + 4u * (uint32_t) lane;
            if constexpr (OUT == kOutF32) {
                reinterpret_cast<float4*>(out)[e >> 2] = make_float4(v[0], v[1], v[2], v[3]);
            } else {
                reinterpret_cast<uint2*>(out)[e >> 2] =
                    make_uint2((uint32_t) bf16_rne(v[0]) | ((uint32_t) bf16_rne(v[1]) << 16),
                               (uint32_t) bf16_rne(v[2]) | ((uint32_t) bf16_rne(v[3]) << 16));
            }
        }
        __syncwarp();  // the stage is reused by the next chunk
    }
}

template <int KV, int CODE, int OUT>
void launch(const uint8_t* c, const uint16_t* s, uint32_t n, void* out, cudaStream_t st) {
    const uint32_t nchunks = n / kChunk;
    const unsigned grid = (unsigned) std::max<uint32_t>(1u, std::min<uint32_t>(4096u, (nchunks + kWarps - 1u) / kWarps));
    sub4_decode_kernel<KV, CODE, OUT><<<grid, kThreads, 0, st>>>(c, s, n, reinterpret_cast<uint8_t*>(out));
}

template <int KV, int CODE>
void launch_out(int out_kind, const uint8_t* c, const uint16_t* s, uint32_t n, void* out, cudaStream_t st) {
    if (out_kind == kOutF32) launch<KV, CODE, kOutF32>(c, s, n, out, st);
    else launch<KV, CODE, kOutBf16>(c, s, n, out, st);
}

}  // namespace
}  // namespace sub4

/// kv in {4, 5, 6, 8} (2.125 / 2.625 / 3.125 / 4.125 bpw), code 0 = c2, 1 = g4, out_kind 0 = FP32, 1 = BF16.
/// Returns 0, or 1 on bad arguments (alignment, n_blocks % 8), or 2 on a launch error.
extern "C" int sub4_decode_cuda(int kv, int code, int out_kind, const uint8_t* d_codes, const uint16_t* d_scales,
                                uint32_t n_blocks, void* d_out, void* stream) {
    using namespace sub4;
    if (!d_codes || !d_scales || !d_out || n_blocks == 0u || (n_blocks % kChunk) != 0u || n_blocks > (1u << 25) ||
        (reinterpret_cast<uintptr_t>(d_codes) & 15u) || (reinterpret_cast<uintptr_t>(d_scales) & 15u) ||
        (reinterpret_cast<uintptr_t>(d_out) & (out_kind == kOutF32 ? 15u : 7u)) || (code != kC2 && code != kG4))
        return 1;
    auto st = (cudaStream_t) stream;
    switch (kv * 2 + code) {
        case 8: launch_out<4, kC2>(out_kind, d_codes, d_scales, n_blocks, d_out, st); break;
        case 9: launch_out<4, kG4>(out_kind, d_codes, d_scales, n_blocks, d_out, st); break;
        case 10: launch_out<5, kC2>(out_kind, d_codes, d_scales, n_blocks, d_out, st); break;
        case 11: launch_out<5, kG4>(out_kind, d_codes, d_scales, n_blocks, d_out, st); break;
        case 12: launch_out<6, kC2>(out_kind, d_codes, d_scales, n_blocks, d_out, st); break;
        case 13: launch_out<6, kG4>(out_kind, d_codes, d_scales, n_blocks, d_out, st); break;
        case 16: launch_out<8, kC2>(out_kind, d_codes, d_scales, n_blocks, d_out, st); break;
        case 17: launch_out<8, kG4>(out_kind, d_codes, d_scales, n_blocks, d_out, st); break;
        default: return 1;
    }
    return cudaGetLastError() == cudaSuccess ? 0 : 2;
}
