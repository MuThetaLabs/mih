// tqt_fgemv2_core.hpp - the r2 ("lean") memory layout of the fused TQT-c2 tensor-core GEMV, shared by the kernels
// (src/tqt_fgemv2.cu) and their CPU emulation (tests/).  The arithmetic is r1's (vendor/fused-r1/include/
// tqt_fused_core.hpp: windows, c2 hash, mma fragment map, epilogue), unchanged: r2 must reproduce r1 bit for bit.
//
// Why r2.  The r1 TC kernel has the same SASS work per weight at every rate (96 IMAD, 64 LOP3, 32 HADD2, 8 HMMA per
// 128-block and lane; KV5 = 335 vs 318-326 instructions), so the 2.625 bpw slowdown on silicon (0.78 us/role vs 0.52 /
// 0.56 at 2.125 / 3.125) is not an ALU / bit-unpack tax.  It is the memory path: every lane fetched its 5 code words
// per row with scattered 32-bit loads from 8 rows of 40-byte blocks (the most L1 line wavefronts per weight of all
// rates: 167 per 2,048 weights vs 117-149), B fragments as 16-byte lane chunks spread over 2 KiB (64 wavefronts), and
// 72 registers (7 CTAs / SM).  r2:
//   * codes + scales of 16 rows x 4 blocks are staged per CTA with coalesced 16-byte loads of whole row segments
//     (128 threads, next group prefetched into registers while the current one is computed) into SMEM with a padded
//     row pitch: the 32 lanes' code-word reads hit <= 2 banks (KV 6: 1) - searched, re-checked by the CPU test;
//   * B fragments (x_rot hi / lo) are stored in fragment order [block][k][lane][4 words]: each 16-byte warp load reads
//     512 contiguous bytes (4 lines instead of 16);
//   * <= 64 registers (__launch_bounds__(128, 8)).
#pragma once

#include "tqt_fused_core.hpp"

#include <cstddef>

namespace sub4f2 {

using namespace sub4f;

constexpr int kTileRows = 16;  // rows of an mma tile = rows of a CTA
constexpr int kGroup = 4;      // 128-blocks staged per group = warps per CTA (warp w computes block 4 j + w)

template <int KV>
struct Stage {
    static constexpr int SEG = kGroup * 2 * KV;                        // words of one row segment (4 blocks)
    static constexpr int PAD = KV == 4 ? 3 : (KV == 8 ? 1 : 4);        // bank-conflict search (README section 2)
    static constexpr int P = SEG + PAD;                                 // SMEM row pitch in words
    static constexpr int WORDS = kTileRows * P;
    static constexpr int U4 = kTileRows * SEG / 4;                      // 16-byte vectors per staged group (32 KV)
    static constexpr int PF = (U4 + 127) / 128;                         // prefetch vectors per thread (128 threads)
    static constexpr bool VEC_STS = (P % 4) == 0;                       // 16-byte SMEM stores possible
};

/// fragment-order index (in FP16 halves) of element i (0..127) of B column n (0..7) of block cb:
/// [cb][k = (i / 8) % 4][lane = 4 n + i / 32][word j = (i / 2) % 4][half i % 2]  - lane (n, t) word 4k + j holds
/// elements 32 t + 8 k + 2 j, +1, exactly the r1 kernel's register bf[4 k + j]
SUB4_HD size_t xbf_index(int cb, int n, int i) {
    const int t = i >> 5, k = (i >> 3) & 3, j = (i >> 1) & 3, h = i & 1, lane = n * 4 + t;
    return (((((size_t) cb * 4 + k) * 32 + lane) * 4 + j) * 2 + h);
}

}  // namespace sub4f2
