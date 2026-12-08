// SPDX-License-Identifier: Apache-2.0
// Provenance: extracted from the TQT-KV kernels written for a fork of the Strata engine (MIT License,
// Copyright (c) 2026 Niko1221 and the Strata contributors; see NOTICE and LICENSE-NOTICE.md).  The open-block
// sealing scheme follows SealKV (Yang et al., arXiv:2612.02036); the FP16 sink follows StreamingLLM (Xiao et al.).
// include/kv_tqt.hpp - Zero-LUT TQT-KV (KV=4: 2.125 bpw, KV=5: 2.625 bpw) with
// R128 Hadamard+S1 duality and exact TQT-CLAMP-1 (<= 0x7BFF) for the full-attention layers of a host engine.
//
// Ported from verified QI2 r3 kernel (csrc/tqt_kv_dual_attn_r3.cu):
//   - Two 128-dim blocks per 256-dim KV head.
//   - Per 256-dim head storage (naturally 4-byte aligned, zero padding):
//       * tqt_kv5 (KV=5, 2.625 bpw): 20 u32 codes + 2 u16 scales = 84 B/head (336 B/cell K+V x 2 heads)
//       * tqt_kv4 (KV=4, 2.125 bpw): 16 u32 codes + 2 u16 scales = 68 B/head (272 B/cell K+V x 2 heads)
//   - Decode attention (`load8_tqt_core<KV>`) is 100% ZERO-LUT ALU + TQT-CLAMP-1, bit-exact with r3.
//   - Opt-in (`--kv tqt_kv5` or `--kv tqt_kv4`): sealkv_q3 and all prior KV modes are 100% untouched.
#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

namespace tqt {

// Standalone shapes and step-array layout (the host engine's own types are not needed).
struct TqtKvShapes {
    int64_t n_head = 0;     ///< query heads
    int64_t n_head_kv = 0;  ///< key/value heads
    int64_t head_dim = 0;   ///< 256 (two 128-dim TQT blocks per head)
    int64_t page_size = 0;  ///< cells per page of the paged pool
};
/// `step` arrays are kStepCount int32 per step in DEVICE memory: [kStepPos] the cell position, [kStepWidth] the number of
/// selected cells (gather path).  Entries 1 and 2 are the caller's own.
enum TqtStepField : int { kStepPos = 0, kStepWidth = 3, kStepCount = 4 };

inline constexpr int      kTqtBlockSize   = 128;
inline constexpr int      kTqtNumStates   = 1024;
inline constexpr int      kTqtNumSteps    = 64;
inline constexpr int      kTqtStageBlock  = 64;                  // 64-token open-page FP16 staging block (64x Viterbi amortization)
inline constexpr int      kTqtStageRows   = 128;                 // 2x64 double-buffered stage (rollback-safe across block boundary)
inline constexpr int      kTqtSinkRows    = 64;                  // Lossless FP16 attention-sink page 0 ([0..63]) stored at stage[128..191]
inline constexpr int      kTqtStageTotalRows = kTqtStageRows + kTqtSinkRows;  // 192 rows = 384 KiB/layer (3.75 MiB total for 10 attention layers)
// Revision 2.1: the per-layer TQT control block.  `sealed_end` points at kTqtCtlInts int32 on the device:
//   [0] sealed_end: cells < it read the sealed TQT pool (+ mu), cells >= it the FP16 stage (the revision-2 meaning, unchanged);
//   [1] [2] the 64-token block whose FP16 rows stage half 0 / 1 holds (-1: none), written by every stage write;
//   [3] reserved (0).
// A prompt or a verify window that starts inside a block (pos0 % 64 != 0) re-reads that block's earlier rows from the stage
// only when its half holds that very block; otherwise they are hydrated first (block 0: an exact copy from the FP16 sink;
// later blocks: decoded from the sealed TQT rows + mu, as revision 2 did for every sealed block).  Revision 2 hydrated whenever the
// block was below sealed_end, which a rejected draft can move past the accepted length (a lossy re-read of exact rows), and
// never on the verify-window path (stale stage rows after a rewind of more than one block).  The whole block travels in the
// conversation checkpoint blob (conversation_state.cpp), so a park / restore is byte-exact.
inline constexpr int      kTqtCtlInts     = 4;
inline constexpr int      kTqtCtlTag0     = 1;                   // index of stage half 0's block tag
inline constexpr int32_t  kTqtCtlNoBlock  = -1;
inline constexpr uint16_t kTqtClampMaxF16 = 0x7BFFu;             // TQT-CLAMP-1 finite scale ceiling
inline constexpr float    kTqtInvSqrt128  = 0.08838834764831845f; // f32 bits 0x3DB504F3
inline constexpr float    kTqtCodeRms4    = 1.2442096106f;       // exact RMS of c2_window_table(4)
inline constexpr float    kTqtCodeRms5    = 1.2447631258f;       // exact RMS of c2_window_table(5)

struct head_tqt_kv5 {
    uint32_t codes[20];   // block 0: [0..9], block 1: [10..19]
    uint16_t scales[2];   // FP16 bits, TQT-CLAMP-1 <= 0x7BFF
};
static_assert(sizeof(head_tqt_kv5) == 84, "head_tqt_kv5 must be 84 bytes (2.625 bpw)");

struct head_tqt_kv4 {
    uint32_t codes[16];   // block 0: [0..7], block 1: [8..15]
    uint16_t scales[2];   // FP16 bits, TQT-CLAMP-1 <= 0x7BFF
};
static_assert(sizeof(head_tqt_kv4) == 68, "head_tqt_kv4 must be 68 bytes (2.125 bpw)");

inline uint64_t kv_tqt_bytes_per_head(int kv_rate, int head_dim) {
    const uint64_t n_blk = (uint64_t) (head_dim / kTqtBlockSize);
    return n_blk * (uint64_t) (8 * kv_rate + 2);  // 84 B (kv=5) or 68 B (kv=4) for head_dim=256
}

inline uint64_t kv_tqt_bytes_per_cell(int kv_rate, const TqtKvShapes& s) {
    return (uint64_t) s.n_head_kv * kv_tqt_bytes_per_head(kv_rate, (int) s.head_dim) * 2;
}

/// Initialize GPU encoder codebook tables and shared-memory attributes ONCE outside CUDA Graph capture.
void tqt_init_encoder_tables();

/// Forward R128 rotation on each 128-dim half of 256-dim rows: H_128 D_S1 x / sqrt(128).
void tqt_rot128_fwd_cuda(const float* src, float* dst, int64_t n_rows_256, void* stream);

/// Fused forward R128 rotation on K and V in-place in one launch (saves 1 launch per attention layer).
void tqt_rot128_fwd_pair_cuda(float* k_buf, float* v_buf, int64_t n_rows_each_256, void* stream);

/// Inverse R128 rotation on each 128-dim half of 256-dim rows: D_S1 H_128 y / sqrt(128).
void tqt_rot128_inv_cuda(const float* src, float* dst, int64_t n_rows_256, void* stream);

/// The control block of a fresh state: sealed_end 0, both stage halves empty (-1), reserved 0 (revision 2.1).
inline void tqt_ctl_fresh(int32_t (&ctl)[kTqtCtlInts]) {
    ctl[0] = 0; ctl[1] = kTqtCtlNoBlock; ctl[2] = kTqtCtlNoBlock; ctl[3] = 0;
}

/// Append `n_steps` (already R128-forward-rotated) cells.
/// When `stage_k`/`stage_v`/`sealed_end` are non-null (revision 2 default): writes FP16 into the 192-row stage (128 open + 64 sink)
/// and launches per-64-tok mean centering (`k_mu`/`v_mu`, optional) + GPU Viterbi encoding ONLY when `(pos & 63) == 63`.
/// When null (legacy/test direct path): encodes every step immediately.
void kv_append_tqt_steps(int kv_rate, uint8_t* k_tqt, uint8_t* v_tqt,
                         uint16_t* k_mu, uint16_t* v_mu,
                         uint16_t* stage_k, uint16_t* stage_v, int32_t* sealed_end,
                         const int32_t* page_table, const int32_t* step, int step_stride, int n_steps,
                         const float* kcur, const float* vcur, const TqtKvShapes& s, void* stream);

void kv_append_tqt_step(int kv_rate, uint8_t* k_tqt, uint8_t* v_tqt,
                        uint16_t* k_mu, uint16_t* v_mu,
                        uint16_t* stage_k, uint16_t* stage_v, int32_t* sealed_end,
                        const int32_t* page_table, const int32_t* step, const float* kcur, const float* vcur,
                        const TqtKvShapes& s, void* stream);

/// Prompt prefill path: append T consecutive (already R128-forward-rotated) cells from pos0.
/// Computes per-64-tok rotated mean `k_mu`/`v_mu` (when non-null), encodes full blocks, stages trailing <64 open tokens.
void kv_append_tqt_batch(int kv_rate, uint8_t* k_tqt, uint8_t* v_tqt,
                         uint16_t* k_mu, uint16_t* v_mu,
                         uint16_t* stage_k, uint16_t* stage_v, int32_t* sealed_end,
                         const int32_t* page_table, int64_t pos0, int64_t T, const float* K, const float* V,
                         const TqtKvShapes& s, void* stream);

/// Gather step[kStepWidth] selected cells into FP16 scratch [id][kv_head][head_dim] (rotated domain, Zero-LUT + mu + FP16 tail/sink).
void kv_gather_tqt_step(int kv_rate, const uint8_t* k_tqt, const uint8_t* v_tqt,
                        const uint16_t* k_mu, const uint16_t* v_mu,
                        const uint16_t* stage_k, const uint16_t* stage_v, const int32_t* sealed_end,
                        const int32_t* page_table, const int32_t* ids, const int32_t* step, int64_t max_ids,
                        const TqtKvShapes& s, uint16_t* k_scratch, uint16_t* v_scratch, void* stream);

/// Host-callable diagnostic helper: decode `n_rows_256` packed `head_tqt_kv4/5` rows into FP32 (rotated domain)
/// using the exact Zero-LUT GPU decoder (for unit/parity testing against tqt_kv_core.py).
void tqt_decode_rows_cuda(int kv_rate, const uint8_t* src_packed, float* dst_f32, int64_t n_rows_256, void* stream);

#if defined(__CUDACC__)

__device__ __forceinline__ uint32_t tqt_rotl16(uint32_t x) {
    return __funnelshift_l(x, x, 16);
}

__device__ __forceinline__ uint32_t tqt_hadd2_rn(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ float tqt_f16_bits_to_f32_clamped(uint16_t h) {
    const uint16_t c = ((h & 0x7FFFu) > kTqtClampMaxF16) ? kTqtClampMaxF16 : h;
    return __half2float(__ushort_as_half(c));
}

/// Exact Zero-LUT 4-window ILP trellis decode for 8 consecutive dims [d0, d0+8) of one 256-dim head.
/// Bit-exact with csrc/tqt_kv_dual_attn_r3.cu (`decode_tok8_ilp`) and `tqt_kv_core.py`.
template <int KV>
__device__ __forceinline__ void load8_tqt_core(const uint8_t* __restrict__ head_bytes, int d0, float* out) {
    static_assert(KV == 4 || KV == 5, "TQT-KV supports KV=4 and KV=5");
    constexpr int      L    = 10 + KV;
    constexpr int      WPB  = 2 * KV;
    constexpr uint32_t HMUL = 0x9E3779B1u << (32 - L);
    constexpr uint32_t HADD = 0x7F4A7C15u << (32 - L);

    const uint32_t* all_codes = reinterpret_cast<const uint32_t*>(head_bytes);
    const uint16_t* scales    = reinterpret_cast<const uint16_t*>(head_bytes + 16 * KV);

    const int blk      = d0 >> 7;                // 0 for [0..127], 1 for [128..255]
    const int step0    = (d0 & 127) >> 1;        // 0, 4, 8, ..., 60 (4 pairs = 8 floats)
    const int b0       = step0 * KV;
    const int q0       = b0 >> 5;
    const int q1       = (q0 + 1 == WPB) ? 0 : (q0 + 1);
    const uint32_t sh  = (uint32_t) (b0 & 31);

    const uint32_t* cptr = all_codes + blk * WPB;
    const uint32_t w0    = __ldg(cptr + q0);
    const uint32_t w1    = __ldg(cptr + q1);
    const uint32_t bits  = __funnelshift_r(w0, w1, sh);

    const uint32_t v0 = bits;
    const uint32_t v1 = bits >> KV;
    const uint32_t v2 = bits >> (2 * KV);
    const uint32_t v3 = bits >> (3 * KV);

    const uint32_t x0 = v0 * HMUL + HADD;
    const uint32_t x1 = v1 * HMUL + HADD;
    const uint32_t x2 = v2 * HMUL + HADD;
    const uint32_t x3 = v3 * HMUL + HADD;

    const uint32_t y0 = tqt_rotl16(x0);
    const uint32_t y1 = tqt_rotl16(x1);
    const uint32_t y2 = tqt_rotl16(x2);
    const uint32_t y3 = tqt_rotl16(x3);

    const uint32_t z0 = y0 * 0x2C1B3C6Du + 0x9E3779B9u;
    const uint32_t z1 = y1 * 0x2C1B3C6Du + 0x9E3779B9u;
    const uint32_t z2 = y2 * 0x2C1B3C6Du + 0x9E3779B9u;
    const uint32_t z3 = y3 * 0x2C1B3C6Du + 0x9E3779B9u;

    const uint32_t u0 = z0 * 0x297A2D39u + 0x7F4A7C15u;
    const uint32_t u1 = z1 * 0x297A2D39u + 0x7F4A7C15u;
    const uint32_t u2 = z2 * 0x297A2D39u + 0x7F4A7C15u;
    const uint32_t u3 = z3 * 0x297A2D39u + 0x7F4A7C15u;

    const uint32_t h0 = tqt_hadd2_rn((z0 & 0x8FFF8FFFu) ^ 0x3B603B60u, (u0 & 0x8FFF8FFFu) ^ 0x3B603B60u);
    const uint32_t h1 = tqt_hadd2_rn((z1 & 0x8FFF8FFFu) ^ 0x3B603B60u, (u1 & 0x8FFF8FFFu) ^ 0x3B603B60u);
    const uint32_t h2 = tqt_hadd2_rn((z2 & 0x8FFF8FFFu) ^ 0x3B603B60u, (u2 & 0x8FFF8FFFu) ^ 0x3B603B60u);
    const uint32_t h3 = tqt_hadd2_rn((z3 & 0x8FFF8FFFu) ^ 0x3B603B60u, (u3 & 0x8FFF8FFFu) ^ 0x3B603B60u);

    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));

    const float sc = tqt_f16_bits_to_f32_clamped(__ldg(scales + blk));
    out[0] = f0.x * sc;
    out[1] = f0.y * sc;
    out[2] = f1.x * sc;
    out[3] = f1.y * sc;
    out[4] = f2.x * sc;
    out[5] = f2.y * sc;
    out[6] = f3.x * sc;
    out[7] = f3.y * sc;
}

/// Exact Zero-LUT single-dimension decode for dim `d in [0, 256)` of one 256-dim head (V accumulation path).
template <int KV>
__device__ __forceinline__ float load1_tqt_core(const uint8_t* __restrict__ head_bytes, int d) {
    static_assert(KV == 4 || KV == 5, "TQT-KV supports KV=4 and KV=5");
    constexpr int      L    = 10 + KV;
    constexpr int      WPB  = 2 * KV;
    constexpr uint32_t HMUL = 0x9E3779B1u << (32 - L);
    constexpr uint32_t HADD = 0x7F4A7C15u << (32 - L);

    const uint32_t* all_codes = reinterpret_cast<const uint32_t*>(head_bytes);
    const uint16_t* scales    = reinterpret_cast<const uint16_t*>(head_bytes + 16 * KV);

    const int blk     = d >> 7;
    const int step    = (d & 127) >> 1;
    const int b0      = step * KV;
    const int q0      = b0 >> 5;
    const int q1      = (q0 + 1 == WPB) ? 0 : (q0 + 1);
    const uint32_t sh = (uint32_t) (b0 & 31);

    const uint32_t* cptr = all_codes + blk * WPB;
    const uint32_t v0    = __funnelshift_r(__ldg(cptr + q0), __ldg(cptr + q1), sh);

    const uint32_t x0 = v0 * HMUL + HADD;
    const uint32_t y0 = tqt_rotl16(x0);
    const uint32_t z0 = y0 * 0x2C1B3C6Du + 0x9E3779B9u;
    const uint32_t u0 = z0 * 0x297A2D39u + 0x7F4A7C15u;
    const uint32_t h0 = tqt_hadd2_rn((z0 & 0x8FFF8FFFu) ^ 0x3B603B60u, (u0 & 0x8FFF8FFFu) ^ 0x3B603B60u);
    const float2   f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float    sc = tqt_f16_bits_to_f32_clamped(__ldg(scales + blk));
    return ((d & 1) ? f0.y : f0.x) * sc;
}

#endif  // __CUDACC__

}  // namespace tqt
