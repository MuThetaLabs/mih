#!/usr/bin/env python3
"""QI2 — Unified Zero-LUT TQT-KV Codec + LSA-32 Page Residual + Hadamard-Dual Direct Attention.

Reuses GV's exact zero-table TQT-c2 trellis math (`kv=4 -> 2.125 bpw`, `kv=5 -> 2.625 bpw`,
TQT-CLAMP-1 `<= 0x7BFF`, `S1` 128-point Hadamard rotation) to seal 256-dim Qwen4 GQA KV cache pages
(`2 x 128` blocks per head vector) and score queries directly in rotated register space:

  Key duality:   <q, D_S1 H_128 (s * u)> == s * <H_128 D_S1 q, u>
  Value duality: sum_t w_t D_S1 H_128 (s_t * u_t) == D_S1 H_128 (sum_t (w_t * s_t) * u_t)

Zero lookup tables, zero per-key Hadamard butterflies, zero decompressed K/V written back to VRAM.
Zero weight or KV tensor hashing.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

BLOCK_SIZE = 128
N_STATES = 1024
N_STEPS = 64
M32 = 0xFFFFFFFF
S1 = (0xE46A0359, 0x42F85949, 0xA4C63BBB, 0x49F250A9)
C_F32 = struct.unpack("<f", struct.pack("<I", 0x3DB504F3))[0]  # f32(1 / sqrt(128))
SUPPORTED_KV_RATES = (4, 5)  # 2.125 bpw (kv=4) and 2.625 bpw (kv=5)

_SIGN_VEC_F64 = np.array([-1.0 if ((S1[i >> 5] >> (i & 31)) & 1) else 1.0 for i in range(BLOCK_SIZE)], dtype=np.float64)
_SIGN_MASK_BOOL = np.array([bool((S1[i >> 5] >> (i & 31)) & 1) for i in range(BLOCK_SIZE)], dtype=bool)
_CODEBOOK_CACHE: Dict[int, Tuple[np.ndarray, np.ndarray, float]] = {}


def bpw_of(kv: int) -> float:
    return (8 * int(kv) * 8 + 16) / float(BLOCK_SIZE)


def bytes_per_block(kv: int) -> int:
    return 8 * int(kv) + 2


def clamp_f16_bits_tqt(x: float) -> int:
    """RNE binary64 -> FP16 bits with TQT-CLAMP-1 (`(h & 0x7FFF) > 0x7BFF -> 0x7BFF`, positive finite)."""
    v = float(x) if (math.isfinite(x) and x > 0.0) else 1.0
    if v >= 65504.0:
        return 0x7BFF
    h = int(np.array([v], dtype=np.float16).view(np.uint16)[0])
    if (h & 0x7FFF) > 0x7BFF:
        return 0x7BFF
    if (h & 0x7FFF) == 0:
        return 0x0001
    return h


def c2_window_table(kv: int) -> Tuple[np.ndarray, np.ndarray, float]:
    """Exact `(c0[2^L], c1[2^L], code_rms)` for `L = 10 + kv` matching GV `tqt_sub4_spec.py` bit-for-bit."""
    kv = int(kv)
    assert kv in SUPPORTED_KV_RATES, f"Unsupported kv={kv}; expected {SUPPORTED_KV_RATES}"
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

    c0 = (lo1 + lo2).astype(np.float16).astype(np.float32)
    c1 = (hi1 + hi2).astype(np.float16).astype(np.float32)
    rms = float(np.sqrt(0.5 * (np.mean(c0.astype(np.float64) ** 2) + np.mean(c1.astype(np.float64) ** 2))))
    _CODEBOOK_CACHE[kv] = (c0, c1, rms)
    return c0, c1, rms


def rot128_forward_f64(w: np.ndarray) -> np.ndarray:
    """Exact forward rotation `r = H_128 D_S1 w / sqrt(128)` in binary64 (`[..., 128]`).

    Dual property: `<rot128_forward(q), u> == <q, unrot128(u)>`.
    """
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


def rot128_forward_lane_f32(w: np.ndarray) -> np.ndarray:
    """Exact FP32 lane-order forward rotation `H_128 D_S1 w * C_F32` matching CUDA `tqt_kv_rotate_query_kernel`."""
    shape_prefix = w.shape[:-1]
    t = w.astype(np.float32, copy=True).reshape(-1, BLOCK_SIZE)
    t = np.where(_SIGN_MASK_BOOL[None, :], -t, t)
    x = t.reshape(-1, 32, 4)
    a0 = np.float32(1.0) * (x[..., 0] + x[..., 1])
    a1 = np.float32(1.0) * (x[..., 0] - x[..., 1])
    a2 = np.float32(1.0) * (x[..., 2] + x[..., 3])
    a3 = np.float32(1.0) * (x[..., 2] - x[..., 3])
    v = np.stack((a0 + a2, a1 + a3, a0 - a2, a1 - a3), axis=-1).astype(np.float32)
    lanes = np.arange(32)
    for m in range(5):
        partner = v[:, lanes ^ (1 << m), :]
        upper = (((lanes >> m) & 1) != 0)[None, :, None]
        v = np.where(upper, (partner - v).astype(np.float32), (v + partner).astype(np.float32))
    out = (v * np.float32(C_F32)).reshape(*shape_prefix, BLOCK_SIZE)
    return out


def unrot128_lane_f32(r: np.ndarray) -> np.ndarray:
    """Bit-exact lane-order un-rotation `D_S1 H_128 r * C_F32` matching GV `tqt_sub4_spec.py` (`[..., 128]`)."""
    shape_prefix = r.shape[:-1]
    x = r.astype(np.float32, copy=False).reshape(-1, 32, 4)
    a0 = np.float32(1.0) * (x[..., 0] + x[..., 1])
    a1 = np.float32(1.0) * (x[..., 0] - x[..., 1])
    a2 = np.float32(1.0) * (x[..., 2] + x[..., 3])
    a3 = np.float32(1.0) * (x[..., 2] - x[..., 3])
    v = np.stack((a0 + a2, a1 + a3, a0 - a2, a1 - a3), axis=-1).astype(np.float32)
    lanes = np.arange(32)
    for m in range(5):
        partner = v[:, lanes ^ (1 << m), :]
        upper = (((lanes >> m) & 1) != 0)[None, :, None]
        v = np.where(upper, (partner - v).astype(np.float32), (v + partner).astype(np.float32))
    t = (v * np.float32(C_F32)).reshape(-1, BLOCK_SIZE)
    t = np.where(_SIGN_MASK_BOOL[None, :], -t, t)
    return t.reshape(*shape_prefix, BLOCK_SIZE)


def decode_blocks_c2(codes: np.ndarray, scales_u16: np.ndarray, kv: int, rot: bool = True) -> np.ndarray:
    """Bit-exact vectorized TQT-c2 decoder (`codes [N, 8*kv] u8`, `scales [N] u16` -> `[N, 128] f32`)."""
    kv = int(kv)
    codes = np.ascontiguousarray(codes, dtype=np.uint8).reshape(-1, 8 * kv)
    scales_u16 = np.ascontiguousarray(scales_u16, dtype=np.uint16).reshape(-1)
    n = codes.shape[0]
    L = 10 + kv
    nbits = N_STEPS * kv
    c0, c1, _ = c2_window_table(kv)

    bits = ((codes[:, :, None] >> np.arange(8, dtype=np.uint8)[None, None, :]) & 1).reshape(n, nbits)
    pos = (kv * np.arange(N_STEPS)[:, None] + np.arange(L)[None, :]) % nbits
    pows = (1 << np.arange(L, dtype=np.int64))[None, None, :]
    win = (bits[:, pos].astype(np.int64) * pows).sum(axis=-1)

    s = scales_u16.view(np.float16).astype(np.float32)[:, None]
    r = np.empty((n, BLOCK_SIZE), dtype=np.float32)
    r[:, 0::2] = (c0[win] * s).astype(np.float32)
    r[:, 1::2] = (c1[win] * s).astype(np.float32)
    return unrot128_lane_f32(r) if rot else r


def decode_blocks_c2_unit_rotated(codes: np.ndarray, kv: int) -> np.ndarray:
    """Decode unit-scale rotated trellis values `u [N, 128] f32` (NO Hadamard un-rotation, NO LUT at runtime)."""
    kv = int(kv)
    codes = np.ascontiguousarray(codes, dtype=np.uint8).reshape(-1, 8 * kv)
    n = codes.shape[0]
    L = 10 + kv
    nbits = N_STEPS * kv
    c0, c1, _ = c2_window_table(kv)

    bits = ((codes[:, :, None] >> np.arange(8, dtype=np.uint8)[None, None, :]) & 1).reshape(n, nbits)
    pos = (kv * np.arange(N_STEPS)[:, None] + np.arange(L)[None, :]) % nbits
    pows = (1 << np.arange(L, dtype=np.int64))[None, None, :]
    win = (bits[:, pos].astype(np.int64) * pows).sum(axis=-1)

    u = np.empty((n, BLOCK_SIZE), dtype=np.float32)
    u[:, 0::2] = c0[win]
    u[:, 1::2] = c1[win]
    return u


def _viterbi_tailbiting_c2(targets_f32: np.ndarray, kv: int) -> np.ndarray:
    """Vectorized 2-pass tail-biting Viterbi encoder (`[B, 64, 2] f32` -> `codes [B, 8*kv] u8`)."""
    kv = int(kv)
    nu = 1 << kv
    B = targets_f32.shape[0]
    c0_tbl, c1_tbl, _ = c2_window_table(kv)

    ns_arr = np.arange(N_STATES, dtype=np.int32)[:, None]
    u_arr = np.arange(nu, dtype=np.int32)[None, :]
    win_mat = (ns_arr << kv) | u_arr
    prev_mat = win_mat & (N_STATES - 1)
    w_c0 = c0_tbl[win_mat]
    w_c1 = c1_tbl[win_mat]

    # Pass 1: find optimal tail-biting start state
    cost = np.zeros((B, N_STATES), dtype=np.float32)
    for p in range(N_STEPS):
        t0 = targets_f32[:, p, 0][:, None, None]
        t1 = targets_f32[:, p, 1][:, None, None]
        d0 = w_c0[None, :, :] - t0
        d1 = w_c1[None, :, :] - t1
        cost = (cost[:, prev_mat] + (d0 * d0 + d1 * d1)).min(axis=2)

    start_state = np.argmin(cost, axis=1).astype(np.int32)

    # Pass 2: pinned tail-biting traceback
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

    u_seq = np.empty((B, N_STEPS), dtype=np.uint8)
    s_cur = start_state.copy()
    b_idx = np.arange(B)
    for p in range(N_STEPS - 1, -1, -1):
        u_p = bp[p, b_idx, s_cur]
        u_seq[:, p] = u_p
        s_cur = ((s_cur << kv) | u_p.astype(np.int32)) & (N_STATES - 1)

    nbits = N_STEPS * kv
    bit_arr = np.zeros((B, nbits), dtype=np.uint8)
    for j in range(kv):
        bit_arr[:, j::kv] = (u_seq >> j) & 1
    bit_bytes = bit_arr.reshape(B, 8 * kv, 8)
    return (bit_bytes * (1 << np.arange(8, dtype=np.uint8))[None, None, :]).sum(axis=2).astype(np.uint8)


def encode_blocks_c2(w_blocks: np.ndarray, kv: int, n_cand: int = 1, rot: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode `[N, 128]` float values into TQT-c2 (`codes [N, 8*kv] u8`, `scales [N] u16`, `w_hat [N, 128] f32`)."""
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
        codes = _viterbi_tailbiting_c2(targets, kv)
        w_hat = decode_blocks_c2(codes, sh, kv, rot=rot)
        diff = w_hat.astype(np.float64) - w_f32.astype(np.float64)
        loss = np.sum(diff * diff, axis=1)
        better = loss < best_loss
        best_loss[better] = loss[better]
        best_codes[better] = codes[better]
        best_scales[better] = sh[better]
        best_what[better] = w_hat[better]

    return best_codes, best_scales, best_what


# ---------------------------------------------------------------------------
# LSA-32 Page Centroid Residual + TQT-KV Sealed Page Representation
# ---------------------------------------------------------------------------


@dataclass
class LsaPcaSubspace:
    """Per-KV-head rank-`r` PCA subspace (`r=32` -> 16 KiB per head in FP16, O(1) across 256K)."""
    mean: np.ndarray        # [D] float16 stored (returned as float32)
    basis: np.ndarray       # [D, r] float16 stored (returned as float32)
    rank: int

    @property
    def storage_bytes(self) -> int:
        return int(self.mean.size * 2 + self.basis.size * 2)


@dataclass
class TqtKvSealedCache:
    """Compressed KV cache for one KV head (`T` tokens, `D = 256` -> `n_blk = D // 128 = 2` blocks/token)."""
    kv: int
    head_dim: int
    n_tokens: int
    page_size: int
    k_codes: np.ndarray       # [T, n_blk, 8*kv] uint8
    k_scales: np.ndarray      # [T, n_blk] uint16 (FP16, TQT-CLAMP-1 <= 0x7BFF)
    v_codes: np.ndarray       # [T, n_blk, 8*kv] uint8
    v_scales: np.ndarray      # [T, n_blk] uint16 (FP16, TQT-CLAMP-1 <= 0x7BFF)
    k_lsa: Optional[LsaPcaSubspace] = None
    k_page_latents: Optional[np.ndarray] = None  # [n_pages, r] float16 (reconstructed as float32)
    v_lsa: Optional[LsaPcaSubspace] = None
    v_page_latents: Optional[np.ndarray] = None  # [n_pages, r] float16

    @property
    def n_blocks_per_vec(self) -> int:
        return self.head_dim // BLOCK_SIZE

    @property
    def payload_bytes(self) -> int:
        tot = int(self.k_codes.nbytes + self.k_scales.nbytes + self.v_codes.nbytes + self.v_scales.nbytes)
        if self.k_lsa is not None and self.k_page_latents is not None:
            tot += self.k_lsa.storage_bytes + int(self.k_page_latents.size * 2)
        if self.v_lsa is not None and self.v_page_latents is not None:
            tot += self.v_lsa.storage_bytes + int(self.v_page_latents.size * 2)
        return tot


def fit_lsa_pca_subspace(x: np.ndarray, rank: int = 32) -> LsaPcaSubspace:
    """Fit training-free rank-`r` PCA subspace on `[T, D]` with honest FP16 storage quantization."""
    xf = x.astype(np.float64)
    T, D = xf.shape
    r = max(1, min(int(rank), D))
    mu = np.mean(xf, axis=0)
    xc = xf - mu[None, :]
    cov = (xc.T @ xc) / float(max(T, 1))
    cov = 0.5 * (cov + cov.T)
    _, evecs = np.linalg.eigh(cov)
    P = evecs[:, -r:][:, ::-1]
    # Deterministic sign orientation (largest-|.| entry positive)
    idx = np.argmax(np.abs(P), axis=0)
    sgn = np.sign(P[idx, np.arange(r)])
    sgn[sgn == 0.0] = 1.0
    P = P * sgn[None, :]

    mu_f16 = mu.astype(np.float16).astype(np.float32)
    P_f16 = P.astype(np.float16).astype(np.float32)
    return LsaPcaSubspace(mean=mu_f16, basis=P_f16, rank=r)


def _compute_lsa_page_residual(x: np.ndarray, page_size: int, rank: int = 32) -> Tuple[LsaPcaSubspace, np.ndarray, np.ndarray]:
    """Extract per-page LSA-32 centroid `c_p = mean_{t in p}(x_t - m_0) @ P` (FP16) and residual `x_t - (m_0 + c_p P^T)`."""
    T, D = x.shape
    assert T % page_size == 0, f"T={T} must be divisible by page_size={page_size}"
    n_pages = T // page_size
    sub = fit_lsa_pca_subspace(x, rank=rank)
    x_pages = x.astype(np.float32).reshape(n_pages, page_size, D)
    page_means = np.mean(x_pages, axis=1)  # [n_pages, D]
    latents = ((page_means - sub.mean[None, :]) @ sub.basis).astype(np.float16).astype(np.float32)  # [n_pages, r]
    page_base = sub.mean[None, :] + latents @ sub.basis.T  # [n_pages, D]
    resid = (x_pages - page_base[:, None, :]).reshape(T, D).astype(np.float32)
    return sub, latents, resid


def seal_kv_cache_tqt(
    k: np.ndarray,
    v: np.ndarray,
    *,
    kv: int,
    page_size: int = 64,
    use_lsa: bool = False,
    lsa_rank: int = 32,
    n_cand: int = 1,
) -> TqtKvSealedCache:
    """Seal `[T, D]` (`D % 128 == 0`, Qwen4 `D = 256`) Key and Value matrices into TQT-KV pages."""
    T, D = k.shape
    assert v.shape == (T, D) and D % BLOCK_SIZE == 0
    n_blk = D // BLOCK_SIZE

    k_lsa = k_lat = v_lsa = v_lat = None
    if use_lsa:
        k_lsa, k_lat, k_res = _compute_lsa_page_residual(k, page_size=page_size, rank=lsa_rank)
        v_lsa, v_lat, v_res = _compute_lsa_page_residual(v, page_size=page_size, rank=lsa_rank)
    else:
        k_res = k.astype(np.float32, copy=False)
        v_res = v.astype(np.float32, copy=False)

    kc, ks, _ = encode_blocks_c2(k_res.reshape(T * n_blk, BLOCK_SIZE), kv=kv, n_cand=n_cand, rot=True)
    vc, vs, _ = encode_blocks_c2(v_res.reshape(T * n_blk, BLOCK_SIZE), kv=kv, n_cand=n_cand, rot=True)

    return TqtKvSealedCache(
        kv=kv,
        head_dim=D,
        n_tokens=T,
        page_size=page_size,
        k_codes=kc.reshape(T, n_blk, 8 * kv),
        k_scales=ks.reshape(T, n_blk),
        v_codes=vc.reshape(T, n_blk, 8 * kv),
        v_scales=vs.reshape(T, n_blk),
        k_lsa=k_lsa,
        k_page_latents=k_lat,
        v_lsa=v_lsa,
        v_page_latents=v_lat,
    )


def materialize_kv_cache_tqt(cache: TqtKvSealedCache) -> Tuple[np.ndarray, np.ndarray]:
    """Reference materialized decoder: reconstructs full `[T, D]` Key & Value matrices (with Hadamard unrot)."""
    T, D, n_blk = cache.n_tokens, cache.head_dim, cache.n_blocks_per_vec
    k_res = decode_blocks_c2(cache.k_codes.reshape(T * n_blk, -1), cache.k_scales.reshape(-1), cache.kv, rot=True).reshape(T, D)
    v_res = decode_blocks_c2(cache.v_codes.reshape(T * n_blk, -1), cache.v_scales.reshape(-1), cache.kv, rot=True).reshape(T, D)

    if cache.k_lsa is not None and cache.k_page_latents is not None:
        k_base = cache.k_lsa.mean[None, :] + cache.k_page_latents @ cache.k_lsa.basis.T  # [n_pages, D]
        k_res = (k_res.reshape(-1, cache.page_size, D) + k_base[:, None, :]).reshape(T, D)
    if cache.v_lsa is not None and cache.v_page_latents is not None:
        v_base = cache.v_lsa.mean[None, :] + cache.v_page_latents @ cache.v_lsa.basis.T
        v_res = (v_res.reshape(-1, cache.page_size, D) + v_base[:, None, :]).reshape(T, D)

    return k_res.astype(np.float32), v_res.astype(np.float32)


def hadamard_dual_direct_attention(
    q: np.ndarray,
    cache: TqtKvSealedCache,
    *,
    softmax_scale: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Hadamard-Dual Register Attention directly against compressed TQT-KV pages.

    - Rotates `q [H_q, D]` ONCE per token into `q_rot [H_q, n_blk, 128]` via `rot128_forward_lane_f32`.
    - Scores `q_rot` directly against un-rotated unit trellis values `u_k` (ZERO per-key Hadamard!).
    - Adds page-constant LSA-32 scalar `<q, m_0> + <q P, c_p>` once per page.
    - Accumulates weighted Values `sum_t (w_t * s_v) * u_v` in rotated space and applies `unrot128_lane_f32`
      EXACTLY ONCE at the end of each output head (ZERO per-value Hadamard, ZERO decompressed K/V in VRAM!).

    Returns `(logits [H_q, T] f32, attn_out [H_q, D] f32)`.
    """
    q_f32 = np.ascontiguousarray(q, dtype=np.float32)
    H_q, D = q_f32.shape
    T = cache.n_tokens
    n_blk = cache.n_blocks_per_vec
    assert D == cache.head_dim
    scale = float(softmax_scale) if softmax_scale is not None else (1.0 / math.sqrt(float(D)))

    # 1. Rotate query ONCE per token (per 128-dim block)
    q_rot = rot128_forward_lane_f32(q_f32.reshape(H_q, n_blk, BLOCK_SIZE))  # [H_q, n_blk, 128]

    # 2. Direct register dot product against unit rotated Key codewords (NO per-key Hadamard!)
    u_k = decode_blocks_c2_unit_rotated(cache.k_codes.reshape(T * n_blk, -1), cache.kv).reshape(T, n_blk, BLOCK_SIZE)
    s_k = cache.k_scales.view(np.float16).astype(np.float32)  # [T, n_blk]

    # Score: sum_b s_{t,b} * <q_rot[h, b], u_k[t, b]>
    block_dots = np.einsum("hbd,tbd->htb", q_rot.astype(np.float64), u_k.astype(np.float64))  # [H_q, T, n_blk]
    scores = np.sum(block_dots * s_k[None, :, :].astype(np.float64), axis=2)  # [H_q, T]

    # Add page-constant LSA-32 Key base term ONCE per page: <q, m_0> + <(q @ P), c_p>
    if cache.k_lsa is not None and cache.k_page_latents is not None:
        q_m0 = q_f32.astype(np.float64) @ cache.k_lsa.mean.astype(np.float64)  # [H_q]
        q_P = q_f32.astype(np.float64) @ cache.k_lsa.basis.astype(np.float64)  # [H_q, r]
        page_bias = q_m0[:, None] + q_P @ cache.k_page_latents.astype(np.float64).T  # [H_q, n_pages]
        scores = scores + np.repeat(page_bias, cache.page_size, axis=1)

    logits = (scores * scale).astype(np.float32)

    # 3. Stable softmax weights
    lg64 = logits.astype(np.float64)
    lg64 = lg64 - np.max(lg64, axis=1, keepdims=True)
    probs = np.exp(lg64)
    probs = probs / np.sum(probs, axis=1, keepdims=True)  # [H_q, T]

    # 4. Dualized Value aggregation in rotated space (ZERO per-value Hadamard!)
    u_v = decode_blocks_c2_unit_rotated(cache.v_codes.reshape(T * n_blk, -1), cache.kv).reshape(T, n_blk, BLOCK_SIZE)
    s_v = cache.v_scales.view(np.float16).astype(np.float32)  # [T, n_blk]
    # Weighted sum in rotated space: acc_rot[h, b, d] = sum_t (probs[h, t] * s_v[t, b]) * u_v[t, b, d]
    ws = probs[:, :, None] * s_v[None, :, :].astype(np.float64)  # [H_q, T, n_blk]
    acc_rot = np.einsum("htb,tbd->hbd", ws, u_v.astype(np.float64)).astype(np.float32)  # [H_q, n_blk, 128]
    # Apply Hadamard un-rotation EXACTLY ONCE per output head!
    out_res = unrot128_lane_f32(acc_rot).reshape(H_q, D)

    if cache.v_lsa is not None and cache.v_page_latents is not None:
        page_mass = probs.reshape(H_q, -1, cache.page_size).sum(axis=2)  # [H_q, n_pages]
        # Sum_p mass[h, p] * (m_0 + c_p @ P^T) = m_0 + (mass @ c) @ P^T
        lat_weighted = page_mass @ cache.v_page_latents.astype(np.float64)  # [H_q, r]
        out_base = cache.v_lsa.mean.astype(np.float64)[None, :] + lat_weighted @ cache.v_lsa.basis.astype(np.float64).T
        out = (out_res.astype(np.float64) + out_base).astype(np.float32)
    else:
        out = out_res

    return logits, out


def reference_materialized_attention(
    q: np.ndarray, k: np.ndarray, v: np.ndarray, *, softmax_scale: Optional[float] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Standard materialized SDPA (`[H_q, D]`, `[T, D]`, `[T, D]` -> `logits [H_q, T]`, `out [H_q, D]`)."""
    D = q.shape[1]
    scale = float(softmax_scale) if softmax_scale is not None else (1.0 / math.sqrt(float(D)))
    scores = (q.astype(np.float64) @ k.astype(np.float64).T) * scale
    logits = scores.astype(np.float32)
    lg = scores - np.max(scores, axis=1, keepdims=True)
    probs = np.exp(lg)
    probs = probs / np.sum(probs, axis=1, keepdims=True)
    out = (probs @ v.astype(np.float64)).astype(np.float32)
    return logits, out


# ---------------------------------------------------------------------------
# Baseline Quantizers for Apples-to-Apples KV Ablation (`Q4_0`, `SealKV-3b`)
# ---------------------------------------------------------------------------


def quantize_dequantize_q4_0(x: np.ndarray, group_size: int = 32) -> np.ndarray:
    """GGML-exact symmetric 4-bit Q4_0 (`[-8, 7]` per 32-element block, FP16 scale -> 4.5 bpw)."""
    orig_shape = x.shape
    xf = x.astype(np.float32).reshape(-1, group_size)
    amax = np.max(np.abs(xf), axis=1, keepdims=True)
    scale = np.where(amax > 0.0, amax / 7.5, 1.0).astype(np.float16).astype(np.float32)
    q = np.clip(np.round(xf / scale), -8.0, 7.0)
    return (q * scale).reshape(orig_shape).astype(np.float32)


def quantize_dequantize_sealkv_q3(x: np.ndarray, page_size: int = 64, group_size: int = 32) -> np.ndarray:
    """SealKV-3b reference: per-64-token-page FP16 channel mean `mu_p` + symmetric 3-bit (`[-4, 3]`) residual (3.5 bpw + mu)."""
    T, D = x.shape
    assert T % page_size == 0
    n_pages = T // page_size
    xp = x.astype(np.float32).reshape(n_pages, page_size, D)
    mu = np.mean(xp, axis=1).astype(np.float16).astype(np.float32)  # [n_pages, D]
    res = (xp - mu[:, None, :]).reshape(-1, group_size)
    amax = np.max(np.abs(res), axis=1, keepdims=True)
    scale = np.where(amax > 0.0, amax / 3.5, 1.0).astype(np.float16).astype(np.float32)
    q = np.clip(np.round(res / scale), -4.0, 3.0)
    rec = (q * scale).reshape(n_pages, page_size, D) + mu[:, None, :]
    return rec.reshape(T, D).astype(np.float32)
