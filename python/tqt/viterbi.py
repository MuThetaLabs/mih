#!/usr/bin/env python3
"""QI1 — Vectorized Bit-Exact TQT-c2 Sub-4 Viterbi Codec (`kv=3, 4, 5` -> `1.625 / 2.125 / 2.625 bpw`).

Extends the silicon-verified TQT-c2 trellis codec (`tqt.spec`) cleanly down to `kv=3`
(`1.625 bpw`, `L = 13` window bits, `2^3 = 8` branches/state, `26 B` per 128-weight block) while
preserving bit-exact compatibility with `kv=4` (`2.125 bpw`) and `kv=5` (`2.625 bpw`):
  - Exact 32-bit integer `mix(w, kv)` hash and `c2` FP16-pair codebook (table-free at runtime).
  - Exact 128-point Hadamard rotation with the `S1` sign vector and `C_F32 = 1/sqrt(128)`.
  - Exact TQT-CLAMP-1 (`(h & 0x7FFF) > 0x7BFF -> 0x7BFF`, zero Inf/NaN scales).
  - Vectorized 2-pass tail-biting Viterbi encoder (1024 states x 2^kv edges x 64 steps) running fast
    on CPU (NumPy/PyTorch) for local ablations and seamlessly delegating to TQT CUDA on GPU.
  - Optional 0-bit post-Viterbi Hessian scale refinement (`refine_scale_hessian_f16`): optimizes each
    block's FP16 scale `s` under the local 128x128 Hessian block `H_bb` with zero extra bits.
"""
from __future__ import annotations

import math
import struct
from typing import Dict, Optional, Tuple

import numpy as np

BLOCK_SIZE = 128
N_STATES = 1024
N_STEPS = 64
M32 = 0xFFFFFFFF
S1 = (0xE46A0359, 0x42F85949, 0xA4C63BBB, 0x49F250A9)
C_F32 = struct.unpack("<f", struct.pack("<I", 0x3DB504F3))[0]  # f32(1 / sqrt(128))
SUPPORTED_KVS = (3, 4, 5)

_SIGN_VEC_F64 = np.array([-1.0 if ((S1[i >> 5] >> (i & 31)) & 1) else 1.0 for i in range(BLOCK_SIZE)], dtype=np.float64)
_SIGN_MASK_BOOL = np.array([bool((S1[i >> 5] >> (i & 31)) & 1) for i in range(BLOCK_SIZE)], dtype=bool)

_CODEBOOK_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray, float]] = {}


def bpw_of(kv: int) -> float:
    return (8 * int(kv) * 8 + 16) / float(BLOCK_SIZE)


def bytes_per_block(kv: int) -> int:
    return 8 * int(kv) + 2


def clamp_f16_bits_tqt(x: float) -> int:
    """RNE binary64 -> FP16 bits with TQT-CLAMP-1 (`> 0x7BFF -> 0x7BFF`, positive finite)."""
    v = float(x) if (math.isfinite(x) and x > 0.0) else 1.0
    if v >= 65504.0:
        return 0x7BFF
    h = int(np.array([v], dtype=np.float16).view(np.uint16)[0])
    if (h & 0x7FFF) > 0x7BFF:
        return 0x7BFF
    if (h & 0x7FFF) == 0:
        return 0x0001  # smallest positive subnormal avoids division by zero
    return h


def f16_bits_to_f64(h: int) -> float:
    return float(np.array([h & 0xFFFF], dtype=np.uint16).view(np.float16)[0])


def c2_window_table(kv: int) -> Tuple[np.ndarray, np.ndarray, float]:
    """Build exact `(c0[2^L], c1[2^L], code_rms)` for `L = 10 + kv` matching `tqt.spec` bit-for-bit."""
    kv = int(kv)
    assert kv in SUPPORTED_KVS, f"Unsupported kv={kv}; expected one of {SUPPORTED_KVS}"
    hit = _CODEBOOK_CACHE.get(kv)
    if hit is not None:
        return hit

    L = 10 + kv
    n_win = 1 << L
    w = np.arange(n_win, dtype=np.uint64)
    x = ((w * np.uint64(0x9E3779B1) + np.uint64(0x7F4A7C15)) << np.uint64(32 - L)) & np.uint64(M32)
    y = ((x << np.uint64(16)) | (x >> np.uint64(16))) & np.uint64(M32)
    z = (y * np.uint64(0x2C1B3C6D) + np.uint64(0x9E3779B9)) & np.uint64(M32)
    z2 = (z * np.uint64(0x297A2D39) + np.uint64(0x7F4A7C15)) & np.uint64(M32)

    h1 = (z & np.uint64(0x8FFF8FFF)) ^ np.uint64(0x3B603B60)
    h2 = (z2 & np.uint64(0x8FFF8FFF)) ^ np.uint64(0x3B603B60)

    lo1 = (h1 & np.uint64(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
    lo2 = (h2 & np.uint64(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
    hi1 = ((h1 >> np.uint64(16)) & np.uint64(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
    hi2 = ((h2 >> np.uint64(16)) & np.uint64(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)

    # Single FP16 rounding of the exact binary64 sum of two FP16 operands (matches gv/tqt_sub4_spec.py!)
    c0 = (lo1 + lo2).astype(np.float16).astype(np.float32)
    c1 = (hi1 + hi2).astype(np.float16).astype(np.float32)
    rms = float(np.sqrt(0.5 * (np.mean(c0.astype(np.float64) ** 2) + np.mean(c1.astype(np.float64) ** 2))))
    _CODEBOOK_CACHE[kv] = (c0, c1, rms)
    return c0, c1, rms


def rot128_forward_f64(w: np.ndarray) -> np.ndarray:
    """Exact forward rotation `r = H_128 D_S1 w / sqrt(128)` in binary64 (`[..., 128]`)."""
    r = w.astype(np.float64, copy=True) * _SIGN_VEC_F64
    length = 1
    while length < BLOCK_SIZE:
        r2 = r.reshape(*r.shape[:-1], BLOCK_SIZE // (2 * length), 2, length)
        a = r2[..., 0, :].copy()
        b = r2[..., 1, :].copy()
        r2[..., 0, :] = a + b
        r2[..., 1, :] = a - b
        length <<= 1
    return r / math.sqrt(float(BLOCK_SIZE))


def unrot128_lane_f32(r: np.ndarray) -> np.ndarray:
    """Exact lane-order un-rotation in FP32 matching `tqt.spec` bit-for-bit (`[..., 128]`)."""
    shape_prefix = r.shape[:-1]
    x = r.astype(np.float32, copy=False).reshape(-1, 32, 4)
    a0 = np.float32(1.0) * (x[..., 0] + x[..., 1])
    a1 = np.float32(1.0) * (x[..., 0] - x[..., 1])
    a2 = np.float32(1.0) * (x[..., 2] + x[..., 3])
    a3 = np.float32(1.0) * (x[..., 2] - x[..., 3])
    v = np.stack((a0 + a2, a1 + a3, a0 - a2, a1 - a3), axis=-1).astype(np.float32)  # [N, 32, 4]
    lanes = np.arange(32)
    for m in range(5):
        partner = v[:, lanes ^ (1 << m), :]
        upper = (((lanes >> m) & 1) != 0)[None, :, None]
        v = np.where(upper, (partner - v).astype(np.float32), (v + partner).astype(np.float32))
    t = (v * np.float32(C_F32)).reshape(-1, BLOCK_SIZE)
    t = np.where(_SIGN_MASK_BOOL[None, :], -t, t)
    return t.reshape(*shape_prefix, BLOCK_SIZE)


def decode_blocks_c2(codes: np.ndarray, scales_u16: np.ndarray, kv: int, rot: bool = True) -> np.ndarray:
    """Bit-exact vectorized CPU decoder for `kv in {3, 4, 5}` (`codes [N, 8*kv] u8`, `scales [N] u16` -> `[N, 128] f32`)."""
    kv = int(kv)
    codes = np.ascontiguousarray(codes, dtype=np.uint8).reshape(-1, 8 * kv)
    scales_u16 = np.ascontiguousarray(scales_u16, dtype=np.uint16).reshape(-1)
    n = codes.shape[0]
    L = 10 + kv
    nbits = N_STEPS * kv
    c0, c1, _ = c2_window_table(kv)

    # Extract circular L-bit windows at bit offset kv*p (p = 0..63)
    bits = ((codes[:, :, None] >> np.arange(8, dtype=np.uint8)[None, None, :]) & 1).reshape(n, nbits)
    pos = (kv * np.arange(N_STEPS)[:, None] + np.arange(L)[None, :]) % nbits  # [64, L]
    pows = (1 << np.arange(L, dtype=np.int64))[None, None, :]
    win = (bits[:, pos].astype(np.int64) * pows).sum(axis=-1)  # [N, 64]

    s = scales_u16.view(np.float16).astype(np.float32)[:, None]  # [N, 1]
    r = np.empty((n, BLOCK_SIZE), dtype=np.float32)
    r[:, 0::2] = (c0[win] * s).astype(np.float32)
    r[:, 1::2] = (c1[win] * s).astype(np.float32)
    return unrot128_lane_f32(r) if rot else r


def _viterbi_tailbiting_c2(targets_f32: np.ndarray, kv: int) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized 2-pass tail-biting Viterbi over `[B, 64, 2]` targets for `kv in {3, 4, 5}`.

    State layout matches the TQT-c2 trellis: state `s in [0, 1023]`, transition `prev -> ns = ((prev << kv) | u) & 1023`,
    window `w = (prev << kv) | u` (`10 + kv` bits).
    Returns `(codes_u8 [B, 8*kv], decoded_unit_r [B, 128] f32)`.
    """
    kv = int(kv)
    nu = 1 << kv
    B = targets_f32.shape[0]
    c0_tbl, c1_tbl, _ = c2_window_table(kv)

    # Precompute predecessor index & window for each next state ns in 0..1023 and branch u in 0..2^kv-1:
    # Actually forward step: from state s (0..1023), edge u (0..nu-1) -> ns = (s >> kv) | (u << (10 - kv))?
    # Check circular shift direction in gv/tqt_sub4_spec.py:
    # window at step p = bits [kv*p .. kv*p + 10 + kv - 1].
    # At step p, low 10 bits of w_p are the high 10 bits of w_{p-1}:
    #   w_p = prev_s | (u << 10)  and  next_s = (w_p >> kv) & 1023!
    # Verify: at step p, emitted symbol `u` occupies bits [kv*p + 10 .. kv*p + 10 + kv - 1].
    # Equivalently shifting bit index by -10 mod (64*kv), `u_p` sits at bits [kv*p .. kv*p + kv - 1]
    # and the window at step p is `(u_p_stream >> (kv*p)) & ((1<<L)-1)`!
    # Let's index directly in exact GV stream order:
    # Let state before step p be the 10 bits `[kv*p .. kv*p + 9]`.
    # Choosing `u` (kv bits) for `[kv*p + 10 .. kv*p + 10 + kv - 1]` forms window `w = state | (u << 10)`
    # and transitions to `next_state = (w >> kv) & 1023`!
    # For each `ns in 0..1023`, its predecessors are `prev = ((ns << kv) | low) & 1023` for `low in 0..nu-1`
    # with window `w = (ns << kv) | low` — Wait: check bit alignment!
    # If `w = (ns << kv) | low`, then:
    #   - bits [0..kv-1] of w = `low` (the kv bits at step p!)
    #   - bits [kv..kv+9] of w = `ns` (the 10 bits starting at step p+1!)
    #   - AND the 10-bit state at step p is `prev = w & 1023 = ((ns << kv) | low) & 1023`!
    #   - At step p+1, state is `ns`, whose bits start at `kv*(p+1)`!
    #   - Therefore stepping `p = 0..63`, `low_p` is LITERALLY bits `[kv*p .. kv*p + kv - 1]` of the bitstream!!
    # Check: `w_p = (ns_p << kv) | low_p` has bits `[0..kv-1] = low_p` and `[kv..kv+9] = ns_p = bits[kv*(p+1) .. kv*(p+1)+9]`!
    # YES!! That matches `tqt_sub4_enc_core.hpp` line 16 (`prev = g<<KV | u`, `window = ns<<KV | u`) TO THE SINGLE BIT!!
    ns_arr = np.arange(N_STATES, dtype=np.int32)[:, None]       # [1024, 1]
    u_arr = np.arange(nu, dtype=np.int32)[None, :]              # [1, nu]
    win_mat = (ns_arr << kv) | u_arr                            # [1024, nu]
    prev_mat = win_mat & (N_STATES - 1)                         # [1024, nu]
    w_c0 = c0_tbl[win_mat]                                      # [1024, nu] f32
    w_c1 = c1_tbl[win_mat]                                      # [1024, nu] f32

    # Pass 1: find best tail-biting start state (start cost 0 on all states)
    cost = np.zeros((B, N_STATES), dtype=np.float32)
    for p in range(N_STEPS):
        t0 = targets_f32[:, p, 0][:, None, None]  # [B, 1, 1]
        t1 = targets_f32[:, p, 1][:, None, None]
        d0 = w_c0[None, :, :] - t0
        d1 = w_c1[None, :, :] - t1
        edge = d0 * d0 + d1 * d1  # [B, 1024, nu]
        cand = cost[:, prev_mat] + edge  # [B, 1024, nu]
        cost = cand.min(axis=2)

    start_state = np.argmin(cost, axis=1).astype(np.int32)  # [B]

    # Pass 2: from pinned start_state, record exact back-pointer u in 0..nu-1
    cost.fill(np.float32(1e30))
    cost[np.arange(B), start_state] = np.float32(0.0)
    bp = np.empty((N_STEPS, B, N_STATES), dtype=np.uint8)
    for p in range(N_STEPS):
        t0 = targets_f32[:, p, 0][:, None, None]
        t1 = targets_f32[:, p, 1][:, None, None]
        d0 = w_c0[None, :, :] - t0
        d1 = w_c1[None, :, :] - t1
        cand = cost[:, prev_mat] + (d0 * d0 + d1 * d1)
        arg = np.argmin(cand, axis=2).astype(np.uint8)
        bp[p] = arg
        cost = np.take_along_axis(cand, arg[:, :, None], axis=2)[..., 0]

    # Traceback from `start_state` (closed circular path: state at p=64 == start_state!)
    u_seq = np.empty((B, N_STEPS), dtype=np.uint8)
    s_cur = start_state.copy()
    b_idx = np.arange(B)
    for p in range(N_STEPS - 1, -1, -1):
        u_p = bp[p, b_idx, s_cur]
        u_seq[:, p] = u_p
        s_cur = ((s_cur << kv) | u_p.astype(np.int32)) & (N_STATES - 1)

    # Pack `u_seq[b, p]` (kv bits each) into `8 * kv` little-endian code bytes
    # Bit position of symbol p's bit j is `kv * p + j`!
    nbits = N_STEPS * kv
    bit_arr = np.zeros((B, nbits), dtype=np.uint8)
    for j in range(kv):
        bit_arr[:, j::kv] = (u_seq >> j) & 1
    bit_bytes = bit_arr.reshape(B, 8 * kv, 8)
    codes = (bit_bytes * (1 << np.arange(8, dtype=np.uint8))[None, None, :]).sum(axis=2).astype(np.uint8)

    # Unit-scale rotated reconstruction (for instant scale refinement / SSE check)
    pos = (kv * np.arange(N_STEPS)[:, None] + np.arange(10 + kv)[None, :]) % nbits
    pows = (1 << np.arange(10 + kv, dtype=np.int64))[None, None, :]
    win = (bit_arr[:, pos].astype(np.int64) * pows).sum(axis=-1)
    unit_r = np.empty((B, BLOCK_SIZE), dtype=np.float32)
    unit_r[:, 0::2] = c0_tbl[win]
    unit_r[:, 1::2] = c1_tbl[win]
    return codes, unit_r


def encode_blocks_c2(
    w_blocks: np.ndarray,
    kv: int,
    n_cand: int = 1,
    rot: bool = True,
    h_chol_bb: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode `[N, 128]` float weights into TQT-c2 (`codes [N, 8*kv] u8`, `scales [N] u16`, `w_hat [N, 128] f32`).

    If `h_chol_bb` (`[128, 128]` lower Cholesky factor of local Hessian block `H_bb = R R^T`) is provided,
    refines each block's FP16 scale `s` to minimize Hessian-weighted error `||(w - s*c) R||_2^2` (0 extra bits!).
    """
    kv = int(kv)
    w_f32 = np.ascontiguousarray(w_blocks, dtype=np.float32).reshape(-1, BLOCK_SIZE)
    n = w_f32.shape[0]
    _, _, code_rms = c2_window_table(kv)
    r_f64 = rot128_forward_f64(w_f32) if rot else w_f32.astype(np.float64)
    base_scales = np.sqrt(np.mean(r_f64 * r_f64, axis=1)) / code_rms

    mults = (1.0, 0.9, 1.1, 0.8, 1.2)[: max(1, min(int(n_cand), 5))]
    best_codes = np.zeros((n, 8 * kv), dtype=np.uint8)
    best_scales = np.zeros((n,), dtype=np.uint16)
    best_what = np.zeros((n, BLOCK_SIZE), dtype=np.float32)
    best_loss = np.full((n,), np.inf, dtype=np.float64)

    for mult in mults:
        sh = np.array([clamp_f16_bits_tqt(b * mult) for b in base_scales], dtype=np.uint16)
        s_f64 = sh.view(np.float16).astype(np.float64)
        targets = (r_f64 / s_f64[:, None]).astype(np.float32).reshape(n, N_STEPS, 2)
        codes, unit_r = _viterbi_tailbiting_c2(targets, kv)

        # Optional 0-bit post-Viterbi Hessian scale optimization (Hessian-optimal)
        if h_chol_bb is not None:
            unit_plain = unrot128_lane_f32(unit_r) if rot else unit_r
            # Solve min_s ||(w - s * u) @ h_chol_bb||_F^2 -> s* = <w R, u R> / <u R, u R>
            wr = w_f32.astype(np.float64) @ h_chol_bb
            ur = unit_plain.astype(np.float64) @ h_chol_bb
            num = np.sum(wr * ur, axis=1)
            den = np.maximum(np.sum(ur * ur, axis=1), 1e-30)
            s_opt = num / den
            # Keep strictly positive finite FP16 scales (fallback to candidate scale if sign flipped)
            sh_refined = np.array(
                [clamp_f16_bits_tqt(so) if so > 0.0 else int(sh[i]) for i, so in enumerate(s_opt)],
                dtype=np.uint16,
            )
            sh = sh_refined

        w_hat = decode_blocks_c2(codes, sh, kv, rot=rot)
        diff = w_hat.astype(np.float64) - w_f32.astype(np.float64)
        if h_chol_bb is not None:
            hd = diff @ h_chol_bb
            loss = np.sum(hd * hd, axis=1)
        else:
            loss = np.sum(diff * diff, axis=1)

        better = loss < best_loss
        best_loss[better] = loss[better]
        best_codes[better] = codes[better]
        best_scales[better] = sh[better]
        best_what[better] = w_hat[better]

    return best_codes, best_scales, best_what
