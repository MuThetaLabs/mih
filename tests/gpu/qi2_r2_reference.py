#!/usr/bin/env python3
"""CPU reference and kernel emulator for cloud-qi2-tqt-kv-r2 (pure NumPy, 1 thread, no GPU).

Three layers:
  1. f64 references: `reference_dual_attention_f64` (TQT-KV, clamp, ragged pages, optional LSA-32 K+V)
     and `reference_plain_attention_f64` (FP16 / BF16 baseline). They are the parity targets.
  2. A lane-level emulator of the CUDA code paths that carry index math: `lane_stream_bits` +
     `c2_window_values` decode, the lane dim layouts, `transpose_reduce`, group max/sum.
  3. `splitk_emulate`: the r2 stage-1 / stage-2 algorithm (GQ query-head groups, splits, 4 warps per
     CTA, NT-token tiles, per-tile online softmax, CTA merge, j-major workspace, log-sum-exp merge,
     one un-rotation per head, V-side LSA). It follows csrc/gqa_splitk_common.cuh statement by
     statement, in float32.

Not verified here: that the CUDA code computes the same as this emulator on silicon. The standalone GPU
parity harness (`gpu_harness_r3.py parity`) settles that on hardware.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from tqt_kv_core import S1, BLOCK_SIZE, rot128_forward_f64, rot128_forward_lane_f32, unrot128_lane_f32

# ---- mirrors of csrc/gqa_splitk_common.cuh (tests parse the header and compare) ----
HEAD_DIM = 256
DIMS_PER_LANE = 8
WARPS_PER_CTA = 4
MAX_GROUP = 8
MIN_TILES_PER_WARP = 4
CTAS_PER_SM_TARGET = 2
MAX_SPLITS = 1024
MAX_LSA_RANK = 32
RTX3090_SMS = 82

M32 = 0xFFFFFFFF
CLAMP_MAX_F16 = 0x7BFF
_LANES = np.arange(32)
_SIGN_F64 = np.array([-1.0 if (S1[i >> 5] >> (i & 31)) & 1 else 1.0 for i in range(BLOCK_SIZE)], dtype=np.float64)


# =====================================================================================
# Split heuristic (mirror of select_num_splits / split_layout / workspace_bytes)
# =====================================================================================
def tile_tokens(gq: int) -> int:
    return 32 // gq


def group_size_for(g: int) -> int:
    gq = MAX_GROUP
    while gq > 1 and g % gq != 0:
        gq >>= 1
    return gq


def select_num_splits(n_q_heads: int, n_kv_heads: int, T: int, num_sms: int) -> int:
    if n_q_heads <= 0 or n_kv_heads <= 0 or T <= 0 or num_sms <= 0:
        return 1
    g = n_q_heads // n_kv_heads
    gq = group_size_for(g)
    ctas_per_split = n_kv_heads * (g // gq)
    min_tokens = WARPS_PER_CTA * tile_tokens(gq) * MIN_TILES_PER_WARP
    want = -(-(CTAS_PER_SM_TARGET * num_sms) // ctas_per_split)
    cap = max(1, T // min_tokens)
    return max(1, min(min(want, cap), MAX_SPLITS))


def split_layout(T: int, s_req: int, gq: int) -> Tuple[int, int]:
    nt = tile_tokens(gq)
    s = 1 if s_req < 1 else min(s_req, MAX_SPLITS)
    chunk = -(-T // s)
    chunk = -(-chunk // nt) * nt
    return chunk, -(-T // chunk)


def effective_splits(n_q_heads: int, n_kv_heads: int, T: int, s_req: int, num_sms: int) -> int:
    gq = group_size_for(n_q_heads // n_kv_heads)
    s = s_req if s_req > 0 else select_num_splits(n_q_heads, n_kv_heads, T, num_sms)
    return split_layout(T, s, gq)[1]


def workspace_bytes(n_q_heads: int, num_splits: int, with_lat: bool) -> int:
    return n_q_heads * num_splits * (HEAD_DIM + 2 + (MAX_LSA_RANK if with_lat else 0)) * 4


# =====================================================================================
# Lane layouts
# =====================================================================================
def tqt_lane_dims() -> np.ndarray:
    """[32, 8] dim index owned by (lane, j): j<4 -> block 0 elem 4*lane+j, j>=4 -> block 1 elem 4*lane+j-4."""
    j = np.arange(DIMS_PER_LANE)[None, :]
    return (j >> 2) * BLOCK_SIZE + 4 * _LANES[:, None] + (j & 3)


def plain_lane_dims() -> np.ndarray:
    """[32, 8] dim index owned by (lane, j) in the FP16 baseline: 8*lane + j."""
    return 8 * _LANES[:, None] + np.arange(DIMS_PER_LANE)[None, :]


# =====================================================================================
# TQT lane decode emulation (lane_stream_bits + c2_window_values + clamp + scale)
# =====================================================================================
def clamp_scale_bits(h: np.ndarray) -> np.ndarray:
    """TQT-CLAMP-1 as the kernel applies it: (h & 0x7FFF) > 0x7BFF -> 0x7BFF."""
    h = np.asarray(h, dtype=np.uint16)
    return np.where((h & 0x7FFF) > CLAMP_MAX_F16, np.uint16(CLAMP_MAX_F16), h).astype(np.uint16)


def _f16_bits_to_f64(bits: np.ndarray) -> np.ndarray:
    return bits.astype(np.uint16).view(np.float16).astype(np.float64)


def c2_window_values_emulated(v: np.ndarray, kv: int) -> Tuple[np.ndarray, np.ndarray]:
    """Kernel hash on a 32-bit stream word (only the low L = 10 + kv bits matter) -> (c0, c1) f32."""
    L = 10 + int(kv)
    hmul = (0x9E3779B1 << (32 - L)) & M32
    hadd = (0x7F4A7C15 << (32 - L)) & M32
    v = np.asarray(v, dtype=np.uint64) & np.uint64(M32)
    x = (v * np.uint64(hmul) + np.uint64(hadd)) & np.uint64(M32)
    y = ((x << np.uint64(16)) | (x >> np.uint64(16))) & np.uint64(M32)
    z = (y * np.uint64(0x2C1B3C6D) + np.uint64(0x9E3779B9)) & np.uint64(M32)
    z2 = (z * np.uint64(0x297A2D39) + np.uint64(0x7F4A7C15)) & np.uint64(M32)
    h1 = (z & np.uint64(0x8FFF8FFF)) ^ np.uint64(0x3B603B60)
    h2 = (z2 & np.uint64(0x8FFF8FFF)) ^ np.uint64(0x3B603B60)
    # add.rn.f16x2: one RN rounding of the exact sum (exact in f64: <= 40 significant bits).
    lo = (_f16_bits_to_f64(h1 & np.uint64(0xFFFF)) + _f16_bits_to_f64(h2 & np.uint64(0xFFFF))).astype(np.float16)
    hi = (_f16_bits_to_f64(h1 >> np.uint64(16)) + _f16_bits_to_f64(h2 >> np.uint64(16))).astype(np.float16)
    return lo.astype(np.float32), hi.astype(np.float32)


def lane_stream_bits_emulated(words: np.ndarray, kv: int) -> np.ndarray:
    """`words [..., 2*kv] u32` -> `[..., 32]` stream words: funnelshift_r(words[q], words[q1], b0 & 31)."""
    kv = int(kv)
    wpb = 2 * kv
    words = np.asarray(words, dtype=np.uint64)
    b0 = 2 * _LANES * kv
    q = b0 >> 5
    q1 = np.where(q + 1 == wpb, 0, q + 1)
    lo = words[..., q]
    hi = words[..., q1]
    return (((hi << np.uint64(32)) | lo) >> (b0 & 31).astype(np.uint64)) & np.uint64(M32)


def decode_block_lanes_emulated(words: np.ndarray, scale_bits: np.ndarray, kv: int) -> np.ndarray:
    """`words [N, 2*kv] u32`, `scale_bits [N] u16` -> `[N, 32, 4]` f32 (lane l holds elems 4l..4l+3)."""
    e = lane_stream_bits_emulated(words, kv)                       # [N, 32]
    a, b = c2_window_values_emulated(e, kv)
    c, d = c2_window_values_emulated(e >> np.uint64(kv), kv)
    s = clamp_scale_bits(scale_bits).view(np.float16).astype(np.float32)[:, None]
    return np.stack((a * s, b * s, c * s, d * s), axis=-1).astype(np.float32)


def codes_u8_to_words(codes_u8: np.ndarray, kv: int) -> np.ndarray:
    """`[..., 8*kv] u8` (LSB-first bitstream) -> `[..., 2*kv] u32` little-endian words."""
    c = np.ascontiguousarray(codes_u8, dtype=np.uint8)
    return c.view("<u4").reshape(*c.shape[:-1], 2 * int(kv))


def decode_tokens_lane_layout(codes_u8: np.ndarray, scale_bits: np.ndarray, kv: int) -> np.ndarray:
    """`codes [T, 2, 8*kv] u8`, `scales [T, 2] u16` -> `[T, 32, 8]` f32 in the TQT lane layout."""
    T = codes_u8.shape[0]
    words = codes_u8_to_words(codes_u8, kv).reshape(T * 2, 2 * int(kv))
    blk = decode_block_lanes_emulated(words, np.asarray(scale_bits, dtype=np.uint16).reshape(-1), kv)
    blk = blk.reshape(T, 2, 32, 4)
    return np.concatenate((blk[:, 0], blk[:, 1]), axis=-1)       # [T, 32, 8]


# =====================================================================================
# Warp primitives
# =====================================================================================
def transpose_reduce_emulated(vals: np.ndarray) -> np.ndarray:
    """`[32, M]` f32 -> `[32]`: lane L gets the warp sum of value index L >> (5 - log2 M)."""
    v = np.array(vals, dtype=np.float32, copy=True)
    n = v.shape[1]
    assert n >= 1 and n <= 32 and (n & (n - 1)) == 0
    for o in (16, 8, 4, 2, 1):
        if n > 1:
            h = n // 2
            upper = ((_LANES & o) != 0)[:, None]
            send = np.where(upper, v[:, :h], v[:, h:n])
            keep = np.where(upper, v[:, h:n], v[:, :h])
            v = (keep + send[_LANES ^ o]).astype(np.float32)
            n = h
        else:
            v[:, :1] = (v[:, :1] + v[_LANES ^ o, :1]).astype(np.float32)
    return v[:, 0].copy()


def _xor_butterfly(x: np.ndarray, nt: int, op: str) -> np.ndarray:
    x = np.array(x, dtype=np.float32, copy=True)
    o = nt // 2
    while o >= 1:
        partner = x[_LANES ^ o]
        x = np.maximum(x, partner) if op == "max" else (x + partner).astype(np.float32)
        o >>= 1
    return x


def _fma32(a, b, c) -> np.ndarray:
    return (np.asarray(a, np.float64) * np.asarray(b, np.float64) + np.asarray(c, np.float64)).astype(np.float32)


# =====================================================================================
# Split-K emulator
# =====================================================================================
@dataclass
class EmuCodec:
    """Per-codec callbacks in lane layout (all arrays f32)."""
    q_lane: Callable[[int], np.ndarray]                 # hq -> [32, 8]
    k_lane: Callable[[int, int], np.ndarray]            # (hkv, t) -> [32, 8]
    v_lane: Callable[[int, int], np.ndarray]            # (hkv, t) -> [32, 8]
    bias: Callable[[int, int], float]                   # (hq, t) -> logit bias (unscaled)
    v_latent: Optional[Callable[[int, int], np.ndarray]] = None   # (hkv, t) -> [32] (zero past rank)


def splitk_stage1_emulate(codec: EmuCodec, n_q: int, n_kv: int, T: int, softmax_scale: float,
                          num_splits: int, num_sms: int = RTX3090_SMS) -> Dict[str, np.ndarray]:
    G = n_q // n_kv
    gq = group_size_for(G)
    nt = tile_tokens(gq)
    s_req = num_splits if num_splits > 0 else select_num_splits(n_q, n_kv, T, num_sms)
    chunk, S = split_layout(T, s_req, gq)
    lat_on = codec.v_latent is not None
    scale = np.float32(softmax_scale)
    ws_acc = np.zeros((n_q, S, HEAD_DIM), dtype=np.float32)
    ws_ml = np.zeros((n_q, S, 2), dtype=np.float32)
    ws_lat = np.zeros((n_q, S, MAX_LSA_RANK), dtype=np.float32)
    g_own = _LANES // nt
    t_own = _LANES % nt
    n_groups = n_kv * (G // gq)
    for grp in range(n_groups):
        hq0 = grp * gq
        hkv = hq0 // G
        q = np.stack([codec.q_lane(hq0 + g) for g in range(gq)])          # [GQ, 32, 8]
        for split in range(S):
            t_begin = split * chunk
            t_end = min(T, t_begin + chunk)
            w_m = np.zeros((WARPS_PER_CTA, gq), np.float32)
            w_l = np.zeros((WARPS_PER_CTA, gq), np.float32)
            w_acc = np.zeros((WARPS_PER_CTA, gq, 32, DIMS_PER_LANE), np.float32)
            w_lat = np.zeros((WARPS_PER_CTA, gq, 32), np.float32)
            for warp in range(WARPS_PER_CTA):
                acc = np.zeros((gq, 32, DIMS_PER_LANE), np.float32)
                lat = np.zeros((gq, 32), np.float32)
                my_m = np.full(32, -np.inf, np.float32)
                my_l = np.zeros(32, np.float32)
                tile0 = t_begin + warp * nt
                while tile0 < t_end:
                    dots = np.zeros((32, gq * nt), np.float32)
                    for t in range(nt):
                        k8 = codec.k_lane(hkv, min(tile0 + t, t_end - 1))
                        for g in range(gq):
                            d = np.zeros(32, np.float32)
                            for j in range(DIMS_PER_LANE):
                                d = _fma32(q[g][:, j], k8[:, j], d)
                            dots[:, g * nt + t] = d
                    red = transpose_reduce_emulated(dots)
                    tok_own = tile0 + t_own
                    x = np.full(32, -np.inf, np.float32)
                    for L in range(32):
                        if tok_own[L] < t_end:
                            b = np.float32(codec.bias(hq0 + g_own[L], int(tok_own[L])))
                            x[L] = np.float32(np.float32(red[L] + b) * scale)
                    tmax = _xor_butterfly(x, nt, "max")
                    m_new = np.maximum(my_m, tmax)
                    with np.errstate(invalid="ignore"):
                        alpha = np.exp((my_m - m_new).astype(np.float32)).astype(np.float32)
                        pv = np.exp((x - m_new).astype(np.float32)).astype(np.float32)
                    psum = _xor_butterfly(pv, nt, "sum")
                    my_l = _fma32(my_l, alpha, psum)
                    my_m = m_new
                    s_alpha = alpha[np.arange(gq) * nt]
                    acc *= s_alpha[:, None, None]
                    lat *= s_alpha[:, None]
                    for t in range(nt):
                        tok = tile0 + t
                        if tok >= t_end:
                            break
                        v8 = codec.v_lane(hkv, tok)
                        cl = codec.v_latent(hkv, tok) if lat_on else np.zeros(32, np.float32)
                        for g in range(gq):
                            pg = pv[g * nt + t]
                            lat[g] = _fma32(pg, cl, lat[g])
                            acc[g] = _fma32(pg, v8, acc[g])
                    tile0 += WARPS_PER_CTA * nt
                w_m[warp] = my_m[np.arange(gq) * nt]
                w_l[warp] = my_l[np.arange(gq) * nt]
                w_acc[warp] = acc
                w_lat[warp] = lat
            # CTA merge
            for g in range(gq):
                mg = np.float32(np.max(w_m[:, g]))
                s_acc = np.zeros((WARPS_PER_CTA, HEAD_DIM), np.float32)
                s_lat = np.zeros((WARPS_PER_CTA, 32), np.float32)
                for w in range(WARPS_PER_CTA):
                    sc = np.float32(0.0) if mg == -np.inf else np.float32(np.exp(np.float32(w_m[w, g] - mg)))
                    s_acc[w] = (w_acc[w, g].T.reshape(-1) * sc).astype(np.float32)   # e = j*32 + lane
                    s_lat[w] = (w_lat[w, g] * sc).astype(np.float32)
                acc_sum = np.zeros(HEAD_DIM, np.float32)
                lat_sum = np.zeros(32, np.float32)
                for w in range(WARPS_PER_CTA):
                    acc_sum = (acc_sum + s_acc[w]).astype(np.float32)
                    lat_sum = (lat_sum + s_lat[w]).astype(np.float32)
                lg = np.float32(0.0)
                if mg != -np.inf:
                    for w in range(WARPS_PER_CTA):
                        lg = _fma32(np.exp(np.float32(w_m[w, g] - mg)), w_l[w, g], lg)
                ws_acc[hq0 + g, split] = acc_sum
                ws_lat[hq0 + g, split] = lat_sum
                ws_ml[hq0 + g, split] = (mg, lg)
    return {"acc": ws_acc, "ml": ws_ml, "lat": ws_lat if lat_on else None, "num_splits": S, "chunk": chunk, "gq": gq}


def merge_partials_emulate(ws: Dict[str, np.ndarray], hq: int) -> Tuple[np.ndarray, np.ndarray, np.float32]:
    """Exact log-sum-exp merge -> (acc [32 lanes, 8] unnormalised, lat [32], L)."""
    S = ws["num_splits"]
    M = np.float32(np.max(ws["ml"][hq, :, 0]))
    acc = np.zeros((32, DIMS_PER_LANE), np.float32)
    lat = np.zeros(32, np.float32)
    L = np.float32(0.0)
    if M == -np.inf:
        return acc, lat, L
    for s in range(S):
        ms, ls = ws["ml"][hq, s]
        w = np.float32(np.exp(np.float32(ms - M)))
        L = _fma32(w, ls, L)
        acc = _fma32(w, ws["acc"][hq, s].reshape(DIMS_PER_LANE, 32).T, acc)
        if ws["lat"] is not None:
            lat = _fma32(w, ws["lat"][hq, s], lat)
    return acc, lat, L


def tqt_stage2_emulate(ws: Dict[str, np.ndarray], n_q: int, G: int, v_mean: Optional[np.ndarray] = None,
                       v_basis: Optional[np.ndarray] = None) -> np.ndarray:
    """Merge, normalise, ONE un-rotation per head, V-side LSA base. Returns out [n_q, 256] f32."""
    out = np.zeros((n_q, HEAD_DIM), np.float32)
    lat_on = ws["lat"] is not None and v_mean is not None and v_basis is not None
    for hq in range(n_q):
        acc, lat, L = merge_partials_emulate(ws, hq)
        inv = np.float32(1.0) / L if L > 0 else np.float32(0.0)
        a = (acc * inv).astype(np.float32)                          # [32, 8]
        b0 = a[:, :4].reshape(BLOCK_SIZE)                           # elem 4*lane + j
        b1 = a[:, 4:].reshape(BLOCK_SIZE)
        o = np.concatenate((unrot128_lane_f32(b0), unrot128_lane_f32(b1)))
        if lat_on:
            hkv = hq // G
            rank = v_basis.shape[-1]
            latn = (lat * inv).astype(np.float32)
            base = v_mean[hkv].astype(np.float32).copy()
            for r in range(rank):
                base = _fma32(latn[r], v_basis[hkv][:, r], base)
            o = (o + base).astype(np.float32)
        out[hq] = o
    return out


def plain_stage2_emulate(ws: Dict[str, np.ndarray], n_q: int) -> np.ndarray:
    out = np.zeros((n_q, HEAD_DIM), np.float32)
    dims = plain_lane_dims()
    for hq in range(n_q):
        acc, _, L = merge_partials_emulate(ws, hq)
        inv = np.float32(1.0) / L if L > 0 else np.float32(0.0)
        out[hq, dims.reshape(-1)] = (acc * inv).astype(np.float32).reshape(-1)
    return out


# =====================================================================================
# TQT-KV inputs, references and the end-to-end emulator
# =====================================================================================
@dataclass
class TqtKvInputs:
    """Kernel-layout TQT-KV inputs for all KV heads (NumPy, host side)."""
    kv: int
    k_codes: np.ndarray        # [n_kv, T, 2, 8*kv] u8  (== [n_kv, T, 2, 2*kv] u32 little-endian)
    k_scales: np.ndarray       # [n_kv, T, 2] u16
    v_codes: np.ndarray
    v_scales: np.ndarray
    page_size: int = 64
    k_mean: Optional[np.ndarray] = None      # [n_kv, 256] f32
    k_basis: Optional[np.ndarray] = None     # [n_kv, 256, r] f32
    k_lat: Optional[np.ndarray] = None       # [n_kv, n_pages, r] f32
    v_mean: Optional[np.ndarray] = None
    v_basis: Optional[np.ndarray] = None
    v_lat: Optional[np.ndarray] = None

    @property
    def n_kv(self) -> int:
        return int(self.k_codes.shape[0])

    @property
    def T(self) -> int:
        return int(self.k_codes.shape[1])

    @property
    def n_pages(self) -> int:
        return -(-self.T // self.page_size)


def random_tqt_inputs(rng: np.random.Generator, n_kv: int, T: int, kv: int, page_size: int = 64,
                      lsa_rank: int = 0, adversarial_scales: bool = True) -> TqtKvInputs:
    """Random codes (every bit pattern is a valid TQT block) and FP16 scales; optional LSA tensors.

    adversarial_scales: about 1 in 16 scale words is inf / NaN / > 0x7BFF / negative, to exercise TQT-CLAMP-1.
    """
    kc = rng.integers(0, 256, size=(n_kv, T, 2, 8 * kv), dtype=np.uint8)
    vc = rng.integers(0, 256, size=(n_kv, T, 2, 8 * kv), dtype=np.uint8)

    def scales() -> np.ndarray:
        s = rng.uniform(0.002, 0.08, size=(n_kv, T, 2)).astype(np.float16).view(np.uint16)
        if adversarial_scales:
            bad = rng.random(size=s.shape) < 1.0 / 16.0
            pool = np.array([0x7C00, 0xFC00, 0x7E00, 0x7FFF, 0x7BFF, 0xFBFF, 0x7C01, 0x0001], dtype=np.uint16)
            s = np.where(bad, pool[rng.integers(0, len(pool), size=s.shape)], s)
        return s.astype(np.uint16)

    inp = TqtKvInputs(kv=kv, k_codes=kc, k_scales=scales(), v_codes=vc, v_scales=scales(), page_size=page_size)
    if lsa_rank > 0:
        n_pages = -(-T // page_size)

        def basis() -> np.ndarray:
            b = rng.normal(0.0, 1.0, size=(n_kv, HEAD_DIM, lsa_rank))
            q_, _ = np.linalg.qr(b)
            return q_.astype(np.float16).astype(np.float32)

        inp.k_mean = rng.normal(0.0, 0.05, size=(n_kv, HEAD_DIM)).astype(np.float16).astype(np.float32)
        inp.v_mean = rng.normal(0.0, 0.05, size=(n_kv, HEAD_DIM)).astype(np.float16).astype(np.float32)
        inp.k_basis = basis()
        inp.v_basis = basis()
        inp.k_lat = rng.normal(0.0, 0.3, size=(n_kv, n_pages, lsa_rank)).astype(np.float16).astype(np.float32)
        inp.v_lat = rng.normal(0.0, 0.3, size=(n_kv, n_pages, lsa_rank)).astype(np.float16).astype(np.float32)
    return inp


def unrot128_f64(r: np.ndarray) -> np.ndarray:
    """x = D_S1 H_128 r / sqrt(128) in f64. rot128_forward_f64 computes H D w / sqrt(128), so
    D H r / sqrt(128) = D (H D (D r)) / sqrt(128) = sign * rot128_forward_f64(sign * r)."""
    return _SIGN_F64 * rot128_forward_f64(_SIGN_F64 * np.asarray(r, np.float64))


def lsa_page_bias_f64(q: np.ndarray, inp: TqtKvInputs) -> Optional[np.ndarray]:
    """[n_q, n_pages] = <q, m0> + (q P) c_p  (unscaled logit units, unrotated q). None without K-LSA."""
    if inp.k_mean is None:
        return None
    n_q = q.shape[0]
    G = n_q // inp.n_kv
    out = np.zeros((n_q, inp.n_pages), np.float64)
    for hq in range(n_q):
        h = hq // G
        qh = q[hq].astype(np.float64)
        out[hq] = qh @ inp.k_mean[h].astype(np.float64) + (qh @ inp.k_basis[h].astype(np.float64)) @ inp.k_lat[h].astype(np.float64).T
    return out


def lsa_page_bias_emulate(q: np.ndarray, inp: TqtKvInputs) -> Optional[np.ndarray]:
    """Mirror of tqt_kv_r2_lsa_page_bias_kernel in float32 (lane-strided dot, xor reduce, per-page FMA)."""
    if inp.k_mean is None:
        return None
    n_q = q.shape[0]
    G = n_q // inp.n_kv
    rank = inp.k_basis.shape[-1]
    out = np.zeros((n_q, inp.n_pages), np.float32)
    for hq in range(n_q):
        h = hq // G
        qh = q[hq].astype(np.float32)
        part = np.zeros(32, np.float32)
        for i in range(HEAD_DIM // 32):
            part = _fma32(qh[i * 32 + _LANES], inp.k_mean[h][i * 32 + _LANES], part)
        qm0 = _xor_butterfly(part, 32, "sum")[0]
        qp = np.zeros(32, np.float32)
        for d in range(HEAD_DIM):
            qp[:rank] = _fma32(qh[d], inp.k_basis[h][d, :rank], qp[:rank])
        for pg in range(inp.n_pages):
            b = np.float32(qm0)
            for r in range(rank):
                b = _fma32(qp[r], inp.k_lat[h][pg, r], b)
            out[hq, pg] = b
    return out


def reference_dual_attention_f64(q: np.ndarray, inp: TqtKvInputs, softmax_scale: float,
                                 page_bias: Optional[np.ndarray] = None) -> np.ndarray:
    """f64 reference: decode (clamped scales) -> un-rotate -> add LSA bases -> softmax attention.

    q: [n_q, 256] UNROTATED. page_bias defaults to lsa_page_bias_f64(q, inp) (None without LSA).
    Materialises K/V in plain space, so it checks the duality, not only the emulator.
    """
    n_q = q.shape[0]
    G = n_q // inp.n_kv
    T, kv = inp.T, inp.kv
    if page_bias is None:
        page_bias = lsa_page_bias_f64(q, inp)
    out = np.zeros((n_q, HEAD_DIM), np.float64)
    pages = np.arange(T) // inp.page_size
    for h in range(inp.n_kv):
        def plain(codes, scales):
            lanes = decode_tokens_lane_layout(codes[h], scales[h], kv).astype(np.float64)   # [T, 32, 8]
            rot = np.zeros((T, HEAD_DIM), np.float64)
            rot[:, tqt_lane_dims().reshape(-1)] = lanes.reshape(T, -1)
            return np.concatenate([unrot128_f64(rot[:, b * BLOCK_SIZE:(b + 1) * BLOCK_SIZE]) for b in range(2)], axis=1)
        k_plain = plain(inp.k_codes, inp.k_scales)
        v_plain = plain(inp.v_codes, inp.v_scales)
        if inp.v_mean is not None:
            v_plain = v_plain + (inp.v_mean[h].astype(np.float64)[None, :]
                                 + inp.v_lat[h].astype(np.float64) @ inp.v_basis[h].astype(np.float64).T)[pages]
        for g in range(G):
            hq = h * G + g
            s = k_plain @ q[hq].astype(np.float64)
            if page_bias is not None:
                s = s + page_bias[hq][pages]
            s = s * float(softmax_scale)
            p = np.exp(s - np.max(s))
            p = p / np.sum(p)
            out[hq] = p @ v_plain
    return out


def tqt_emulator_codec(q_rot: np.ndarray, inp: TqtKvInputs, page_bias: Optional[np.ndarray]) -> EmuCodec:
    dims = tqt_lane_dims()
    k_dec = [decode_tokens_lane_layout(inp.k_codes[h], inp.k_scales[h], inp.kv) for h in range(inp.n_kv)]
    v_dec = [decode_tokens_lane_layout(inp.v_codes[h], inp.v_scales[h], inp.kv) for h in range(inp.n_kv)]
    ps = inp.page_size
    pb = None if page_bias is None else page_bias.astype(np.float32)
    v_latent = None
    if inp.v_lat is not None:
        rank = inp.v_lat.shape[-1]

        def v_latent(hkv: int, t: int) -> np.ndarray:
            c = np.zeros(32, np.float32)
            c[:rank] = inp.v_lat[hkv][t // ps]
            return c

    return EmuCodec(
        q_lane=lambda hq: q_rot.reshape(-1, HEAD_DIM)[hq][dims].astype(np.float32),
        k_lane=lambda hkv, t: k_dec[hkv][t],
        v_lane=lambda hkv, t: v_dec[hkv][t],
        bias=(lambda hq, t: 0.0) if pb is None else (lambda hq, t: float(pb[hq, t // ps])),
        v_latent=v_latent,
    )


def tqt_r2_emulate(q: np.ndarray, inp: TqtKvInputs, softmax_scale: float, num_splits: int = 0,
                   num_sms: int = RTX3090_SMS, page_bias: Optional[np.ndarray] = None) -> Tuple[np.ndarray, int]:
    """Full r2 path on CPU: rotate q once, page bias (kernel mirror), stage 1, stage 2. -> (out, splits)."""
    n_q = q.shape[0]
    q_rot = rot128_forward_lane_f32(q.astype(np.float32).reshape(n_q, 2, BLOCK_SIZE))
    if page_bias is None:
        page_bias = lsa_page_bias_emulate(q, inp)
    codec = tqt_emulator_codec(q_rot, inp, page_bias)
    ws = splitk_stage1_emulate(codec, n_q, inp.n_kv, inp.T, softmax_scale, num_splits, num_sms)
    out = tqt_stage2_emulate(ws, n_q, n_q // inp.n_kv, inp.v_mean, inp.v_basis)
    return out, ws["num_splits"]


# =====================================================================================
# FP16 / BF16 baseline
# =====================================================================================
def round_to_bf16(x: np.ndarray) -> np.ndarray:
    """f32 -> bf16 (RNE) -> f32."""
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    r = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16
    return (r & 0xFFFFFFFF).astype(np.uint32).view(np.float32)


def reference_plain_attention_f64(q: np.ndarray, k: np.ndarray, v: np.ndarray, softmax_scale: float) -> np.ndarray:
    """q [n_q, 256], k/v [n_kv, T, 256] (already rounded to the storage type) -> out [n_q, 256] f64."""
    n_q = q.shape[0]
    n_kv = k.shape[0]
    G = n_q // n_kv
    out = np.zeros((n_q, HEAD_DIM), np.float64)
    for hq in range(n_q):
        h = hq // G
        s = (k[h].astype(np.float64) @ q[hq].astype(np.float64)) * float(softmax_scale)
        p = np.exp(s - np.max(s))
        out[hq] = (p / np.sum(p)) @ v[h].astype(np.float64)
    return out


def plain_r2_emulate(q: np.ndarray, k: np.ndarray, v: np.ndarray, softmax_scale: float, num_splits: int = 0,
                     num_sms: int = RTX3090_SMS) -> Tuple[np.ndarray, int]:
    dims = plain_lane_dims()
    kf = k.astype(np.float32)
    vf = v.astype(np.float32)
    codec = EmuCodec(
        q_lane=lambda hq: q[hq][dims].astype(np.float32),
        k_lane=lambda hkv, t: kf[hkv, t][dims],
        v_lane=lambda hkv, t: vf[hkv, t][dims],
        bias=lambda hq, t: 0.0,
        v_latent=None,
    )
    n_q = q.shape[0]
    ws = splitk_stage1_emulate(codec, n_q, k.shape[0], k.shape[1], softmax_scale, num_splits, num_sms)
    return plain_stage2_emulate(ws, n_q), ws["num_splits"]


def default_softmax_scale() -> float:
    return 1.0 / math.sqrt(float(HEAD_DIM))
