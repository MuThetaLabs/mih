#!/usr/bin/env python3
"""mih7_ldlq.py - Weapon A/B/C: reference Block-128 LDLQ feedback, per-expert blended Hessians, & stratified RCO probing.

Pure math + optional PyTorch/CUDA dispatch using Mih7CudaLib.encode_role/decode_role.
Zero CUDA initialization at import. Works for all k=1..8 and both dim=2048 (GU) & dim=512 (down).
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import mih7_writer as mw

BLOCK_SIZE = 128
HESS_DAMP_LADDER: Tuple[float, ...] = (0.01, 0.02, 0.05, 0.1, 0.25, 1.0)
_TORCH_BASIS_CACHE: Dict[Tuple[str, str], Tuple[Any, Any]] = {}


def _get_torch_basis_and_eye128(device, dtype):
    """Cache signed H128 basis and I_128 per (device, dtype) to eliminate redundant H2D copies."""
    import torch

    key = (str(device), str(dtype))
    got = _TORCH_BASIS_CACHE.get(key)
    if got is None:
        basis = torch.as_tensor(h128_matrix_np(), device=device, dtype=dtype)
        eye128 = torch.eye(BLOCK_SIZE, device=device, dtype=dtype)
        got = (basis, eye128)
        _TORCH_BASIS_CACHE[key] = got
    return got


def clear_torch_caches() -> None:
    _TORCH_BASIS_CACHE.clear()


@lru_cache(maxsize=1)
def h128_matrix_np() -> np.ndarray:
    """Normalized signed H128 orthogonal matrix (float64) matching MIH7 wire sign mask."""
    sign = np.unpackbits(
        np.asarray(mw.H128_SIGN_MASK, dtype="<u4").view(np.uint8), bitorder="little"
    ).astype(np.float64)
    b = np.diag(1.0 - 2.0 * sign)
    for i in range(7):
        t = b.reshape(-1, 2, 1 << i)
        l, r = t[:, 0].copy(), t[:, 1].copy()
        t[:, 0], t[:, 1] = l + r, l - r
    return b / math.sqrt(128.0)


def shrinkage_weight(n_e: float, alpha: float = 0.50, prior_n: float = 64.0) -> float:
    """Empirical-Bayes shrinkage weight w_e = alpha * n_e / (n_e + prior_n)."""
    if not (0.0 <= alpha <= 1.0):
        raise ValueError(f"hess_alpha must be in [0, 1], got {alpha}")
    if prior_n <= 0.0:
        raise ValueError(f"prior_n must be > 0, got {prior_n}")
    ne = max(0.0, float(n_e))
    return float(alpha) * ne / (ne + float(prior_n))


def blend_expert_hessian_np(
    h_exp: np.ndarray,
    h_pool: np.ndarray,
    n_e: float,
    *,
    alpha: float = 0.50,
    prior_n: float = 64.0,
) -> np.ndarray:
    """Shrink per-expert Hessian toward layer pool: (1 - w_e) * H_pool + w_e * H_exp."""
    w_e = shrinkage_weight(n_e, alpha=alpha, prior_n=prior_n)
    if w_e <= 0.0:
        return np.asarray(h_pool, dtype=np.float64).copy()
    return (1.0 - w_e) * np.asarray(h_pool, dtype=np.float64) + w_e * np.asarray(h_exp, dtype=np.float64)


def blend_expert_hessian_torch(h_exp, h_pool, n_e: float, *, alpha: float = 0.50, prior_n: float = 64.0):
    w_e = shrinkage_weight(n_e, alpha=alpha, prior_n=prior_n)
    if w_e <= 0.0:
        return h_pool.clone()
    return h_pool.mul(1.0 - w_e).add(h_exp, alpha=w_e)


def stratified_rows(size: int, divisor: int, layer: int, role: int) -> np.ndarray:
    """One row per stratum with nested 1/32 -> 1/4 -> 1 selection matching mih60_r11.py."""
    sz = int(size)
    div = int(divisor)
    if div not in (1, 4, 32) or sz <= 0 or sz % div != 0:
        raise ValueError(f"bad row probe geometry size={sz} divisor={div}")
    if div == 1:
        return np.arange(sz, dtype=np.int64)
    rng = np.random.default_rng(55911 + int(layer) * 3 + int(role))
    quarter = np.arange(0, sz, 4, dtype=np.int64) + rng.integers(4, size=sz // 4)
    if div == 4:
        return quarter
    return quarter[np.arange(0, len(quarter), 8, dtype=np.int64) + rng.integers(8, size=sz // 32)]


def recheck_set_k1_8(
    costs_q: np.ndarray,
    k_min: int,
    k_max: int,
    kmax_cap: int,
    pct: int = 25,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """Identify dual-price boundary roles for quarter-row RCO recheck over arbitrary [k_min, k_max]."""
    if pct not in (0, 25):
        raise ValueError(f"recheck_pct must be 0 or 25, got {pct}")
    q = np.asarray(costs_q, dtype=np.float64)
    if q.ndim != 2 or not (1 <= k_min <= k_max <= q.shape[1]):
        raise ValueError(f"invalid recheck bounds [{k_min}, {k_max}] for shape {q.shape}")
    sub = q[:, k_min - 1 : k_max]
    n_items, n_w = sub.shape
    spend_cap = int(kmax_cap) - n_items * int(k_min)
    if spend_cap < 0 or spend_cap > n_items * (n_w - 1):
        raise ValueError(f"infeasible kmax_cap={kmax_cap} for n={n_items}, bounds=[{k_min}, {k_max}]")
    if pct == 0 or n_w == 1:
        return np.zeros((0,), dtype=np.int64), 0.0, np.zeros((n_items,), dtype=np.float64)
    inc = np.arange(n_w, dtype=np.float64)
    lo, hi = 0.0, float(np.max(sub)) + 1.0
    for _ in range(56):
        price = 0.5 * (lo + hi)
        if int(np.argmin(sub + price * inc[None, :], axis=1).sum()) > spend_cap:
            lo = price
        else:
            hi = price
    pair = np.sort(sub + hi * inc[None, :], axis=1)
    gaps = (pair[:, 1] - pair[:, 0]) / max(1.0, hi)
    n_take = (n_items * int(pct)) // 100
    ids = np.argsort(gaps, kind="stable")[:n_take].astype(np.int64)
    return ids, float(hi), gaps


def metric_and_feedback_np(
    h: np.ndarray,
    *,
    use_h128_basis: bool = True,
    chol_dtype: str = "float64",
) -> Tuple[List[np.ndarray], List[Optional[np.ndarray]], float]:
    """Exact CPU reference for right-to-left damped Cholesky Schur-complement metric & feedback.

    Supports `chol_dtype="float64"` (exact reference) or `"fp32_fallback"` (FP32 Cholesky with
    automatic FP64 fallback if non-PD or nonfinite, matching Blackwell r9 fast path).
    """
    h_in = np.asarray(h, dtype=np.float64)
    if h_in.ndim != 2 or h_in.shape[0] != h_in.shape[1] or h_in.shape[0] % BLOCK_SIZE != 0:
        raise ValueError(f"invalid covariance shape {h_in.shape}")
    if chol_dtype == "fp32_fallback":
        try:
            dim = int(h_in.shape[0])
            h32 = np.asarray(0.5 * (h_in + h_in.T), dtype=np.float32)
            mean_d32 = max(1e-8, float(np.mean(np.diag(h32))))
            eye32 = np.eye(dim, dtype=np.float32)
            eye128_32 = np.eye(BLOCK_SIZE, dtype=np.float32)
            lower32 = None
            used_damp = 0.0
            ridge32 = 0.0
            for damp in HESS_DAMP_LADDER:
                ridge32 = float(damp) * mean_d32
                try:
                    lower32 = np.linalg.cholesky(h32 + np.float32(ridge32) * eye32)
                    used_damp = float(damp)
                    break
                except np.linalg.LinAlgError:
                    continue
            if lower32 is not None:
                basis32 = h128_matrix_np().astype(np.float32) if use_h128_basis else eye128_32
                diag_l: List[np.ndarray] = []
                proj_l: List[Optional[np.ndarray]] = []
                for lo in range(0, dim, BLOCK_SIZE):
                    hi = lo + BLOCK_SIZE
                    l_bb = lower32[lo:hi, lo:hi]
                    schur = l_bb @ l_bb.T - np.float32(ridge32) * eye128_32
                    rot = basis32.T @ schur @ basis32 if use_h128_basis else schur
                    tr_mean = max(1e-25, float(np.mean(np.diag(rot))))
                    normed = rot / np.float32(tr_mean)
                    a_b = np.float32(0.5) * (eye128_32 + np.float32(0.5) * (normed + normed.T))
                    if not np.all(np.isfinite(a_b)):
                        raise np.linalg.LinAlgError("nonfinite FP32 metric")
                    diag_l.append(np.ascontiguousarray(a_b, dtype=np.float32))
                    if hi == dim:
                        proj_l.append(None)
                    else:
                        sol = np.linalg.solve(l_bb.T, lower32[hi:, lo:hi].T)
                        if not np.all(np.isfinite(sol)):
                            raise np.linalg.LinAlgError("nonfinite FP32 proj")
                        proj_l.append(np.ascontiguousarray(sol.T, dtype=np.float32))
                return diag_l, proj_l, used_damp
        except np.linalg.LinAlgError:
            pass
    h64 = h_in
    dim = int(h64.shape[0])
    h64 = 0.5 * (h64 + h64.T)
    mean_d = max(1e-8, float(np.mean(np.diag(h64))))
    eye = np.eye(dim, dtype=np.float64)
    eye128 = np.eye(BLOCK_SIZE, dtype=np.float64)
    lower = None
    used_damp = 0.0
    ridge = 0.0
    for damp in HESS_DAMP_LADDER:
        ridge = damp * mean_d
        try:
            lower = np.linalg.cholesky(h64 + ridge * eye)
            used_damp = damp
            break
        except np.linalg.LinAlgError:
            continue
    if lower is None:
        raise ValueError("covariance failed damped Cholesky for all damp factors")

    basis = h128_matrix_np() if use_h128_basis else eye128
    diag_list: List[np.ndarray] = []
    proj_list: List[Optional[np.ndarray]] = []
    for lo in range(0, dim, BLOCK_SIZE):
        hi = lo + BLOCK_SIZE
        l_bb = lower[lo:hi, lo:hi]
        schur = l_bb @ l_bb.T - ridge * eye128
        rot = basis.T @ schur @ basis if use_h128_basis else schur
        tr_mean = max(1e-25, float(np.mean(np.diag(rot))))
        normed = rot / tr_mean
        a_b = 0.5 * (eye128 + 0.5 * (normed + normed.T))
        diag_list.append(a_b.astype(np.float32))
        if hi == dim:
            proj_list.append(None)
        else:
            # Solve l_bb.T @ X = lower[hi:, lo:hi].T -> P = X.T = lower[hi:, lo:hi] @ l_bb^{-1}
            rhs = lower[hi:, lo:hi].T
            sol = np.linalg.solve(l_bb.T, rhs)
            proj_list.append(sol.T.astype(np.float32))
    return diag_list, proj_list, float(used_damp)


def _factor_metric_and_feedback_single_dtype(h, *, use_h128_basis: bool, compute_dtype):
    import torch

    dim = int(h.shape[-1])
    hw = h.to(dtype=compute_dtype)
    hw = 0.5 * (hw + hw.transpose(-2, -1))
    mean_d = hw.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None].clamp_min(1e-8)
    eye = torch.eye(dim, device=h.device, dtype=compute_dtype)
    basis, eye128 = _get_torch_basis_and_eye128(h.device, compute_dtype)
    lower = None
    used_damp = 0.0
    ridge = None
    for damp in HESS_DAMP_LADDER:
        ridge = damp * mean_d
        l_try, info = torch.linalg.cholesky_ex(hw + ridge * eye)
        if not bool(info.any().item()):
            lower = l_try
            used_damp = damp
            break
    if lower is None or ridge is None:
        return None
    diag_list: List[Any] = []
    proj_list: List[Optional[Any]] = []
    for lo in range(0, dim, BLOCK_SIZE):
        hi = lo + BLOCK_SIZE
        l_bb = lower[..., lo:hi, lo:hi]
        schur = l_bb @ l_bb.transpose(-2, -1) - ridge * eye128
        rot = (basis.T @ schur @ basis) if use_h128_basis else schur
        tr_mean = rot.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None].clamp_min(1e-25)
        normed = rot / tr_mean
        a_b = 0.5 * (eye128 + 0.5 * (normed + normed.transpose(-2, -1)))
        diag_list.append(a_b.float().contiguous())
        if hi == dim:
            proj_list.append(None)
        else:
            rhs = lower[..., hi:, lo:hi].transpose(-2, -1)
            sol = torch.linalg.solve_triangular(l_bb.transpose(-2, -1), rhs, upper=True)
            proj_list.append(sol.transpose(-2, -1).float().contiguous())
    if not bool(torch.isfinite(torch.stack(diag_list)).all().item()):
        return None
    return diag_list, proj_list, float(used_damp)


def metric_and_feedback_torch(
    h,
    *,
    use_h128_basis: bool = True,
    chol_mode: str = "fp32_fallback",
) -> Tuple[List[Any], List[Optional[Any]], float]:
    """Fast batched PyTorch right-to-left damped Cholesky Schur-complement metric & feedback.

    chol_mode:
      - "fp32_fallback" (default): FP32 Cholesky on GPU (64x faster on Blackwell sm_120 1:64 FP64!),
        auto-falling back to FP64 on any non-PD/nonfinite matrix.
      - "gpu_fp64": exact r8 FP64 GPU path.
      - "cpu_fp64": exact FP64 Cholesky via CPU LAPACK (fast on 48-vCPU hosts).
    """
    import torch

    if h.ndim not in (2, 3) or int(h.shape[-1]) != int(h.shape[-2]) or int(h.shape[-1]) % BLOCK_SIZE != 0:
        raise ValueError(f"invalid covariance shape {tuple(h.shape)}")
    if chol_mode == "cpu_fp64":
        dev = h.device
        got = _factor_metric_and_feedback_single_dtype(h.cpu(), use_h128_basis=use_h128_basis, compute_dtype=torch.float64)
        if got is None:
            raise ValueError("covariance failed CPU FP64 damped Cholesky")
        d_l, p_l, damp = got
        return [d.to(dev).contiguous() for d in d_l], [None if p is None else p.to(dev).contiguous() for p in p_l], damp
    if chol_mode == "fp32_fallback":
        got = _factor_metric_and_feedback_single_dtype(h, use_h128_basis=use_h128_basis, compute_dtype=torch.float32)
        if got is not None:
            return got
    elif chol_mode != "gpu_fp64":
        raise ValueError(f"invalid chol_mode={chol_mode!r}")
    got64 = _factor_metric_and_feedback_single_dtype(h, use_h128_basis=use_h128_basis, compute_dtype=torch.float64)
    if got64 is None:
        raise ValueError("covariance failed damped Cholesky for all damp factors")
    return got64


def clipped_target_np(w: np.ndarray, error_after: Optional[np.ndarray], projection: Optional[np.ndarray]) -> np.ndarray:
    """Apply LDLQ error feedback with exact 1.5x per-row norm guard (CPU NumPy)."""
    wf = np.asarray(w, dtype=np.float32)
    if projection is None or error_after is None:
        return np.ascontiguousarray(wf)
    fb = np.asarray(error_after, dtype=np.float32) @ np.asarray(projection, dtype=np.float32)
    w_norm = np.maximum(1e-8, np.linalg.norm(wf, axis=-1, keepdims=True))
    fb_norm = np.maximum(1e-12, np.linalg.norm(fb, axis=-1, keepdims=True))
    scale = np.minimum(1.0, 1.5 * w_norm / fb_norm)
    return np.ascontiguousarray(wf - fb * scale)


def clipped_target_torch(w, error_after, projection):
    """Apply LDLQ error feedback with exact 1.5x per-row norm guard (PyTorch)."""
    if projection is None or error_after is None:
        return w.contiguous()
    fb = error_after @ projection
    ratio = 1.5 * w.norm(dim=-1, keepdim=True).clamp_min(1e-8) / fb.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return (w - fb * ratio.clamp(max=1.0)).contiguous()


def select_rows_np(
    stock: Tuple[np.ndarray, np.ndarray, np.ndarray],
    feedback: Tuple[np.ndarray, np.ndarray, np.ndarray],
    x_held: np.ndarray,
    w: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-row selection comparing stock vs LDLQ on held activations (never mixes trajectories)."""
    sc, ss, sd = stock
    fc, fs, fd = feedback
    wf = np.asarray(w, dtype=np.float64)
    xh = np.asarray(x_held, dtype=np.float64)
    base = np.sum(((np.asarray(sd, dtype=np.float64) - wf) @ xh.T) ** 2, axis=-1)
    alt = np.sum(((np.asarray(fd, dtype=np.float64) - wf) @ xh.T) ** 2, axis=-1)
    use = alt < base
    c = np.where(use[:, None, None], fc, sc)
    s = np.where(use[:, None], fs, ss)
    return c, s, use, base, alt


def select_rows_torch(stock, feedback, x_held, w, h_fallback=None):
    """Per-row selection comparing stock vs LDLQ on held activations (or Hessian quadratic if panel empty)."""
    import torch

    sc, ss, sd = stock
    fc, fs, fd = feedback

    def _cost(dec):
        diff = (dec - w).double()
        if x_held is not None and int(x_held.shape[0]) > 0:
            return (diff @ x_held.double().T).square().sum(dim=-1)
        if h_fallback is not None:
            hd = h_fallback.double()
            return ((diff @ hd) * diff).sum(dim=-1)
        return diff.square().sum(dim=-1)

    base = _cost(sd)
    alt = _cost(fd)
    use = alt < base
    c = torch.where(use[:, None, None], fc, sc)
    s = torch.where(use[:, None], fs, ss)
    return c, s, use, base, alt


def encode_role_ldlq(
    cuda_lib,
    w_f32,
    h_full,
    *,
    k: int,
    panel_x=None,
    h16: bool = False,
    bypass_h128: bool = False,
    n_cand: int = 3,
    stock_n_cand: int = 1,
    row_mode: str = "select",
    shared_mf=None,
    gsq: bool = True,
) -> Tuple[Any, Any, Any, Dict[str, Any]]:
    """Encode a single [rows, cols] role with block-128 LDLQ feedback & optional per-row stock/LDLQ select.

    Returns (codes_u8 [rows*n_blk, 8*k], scales_i16 [rows*n_blk], decoded_f32 [rows, cols], stats_dict).
    """
    import torch

    if row_mode not in ("select", "ldlq", "stock"):
        raise ValueError(f"invalid row_mode={row_mode!r}")
    if h16 and row_mode == "select":
        raise ValueError("h16=True with row_mode='select' is forbidden (row mixing corrupts H16 groups); use tflag_mode='plain_h128' or row_mode='ldlq'/'stock'")
    if cols % BLOCK_SIZE != 0:
        raise ValueError(f"cols={cols} must be divisible by 128")
    n_blk = cols // BLOCK_SIZE
    wf = w_f32.contiguous().float()
    dev = wf.device
    # When H16 is enabled, output H16 commutes with column-wise Schur elimination.
    wf_work = cuda_lib.h16_transform(wf) if h16 else wf
    stock_c = stock_s = stock_dec = None
    fb_c = fb_s = fb_dec = None
    damp_used = 0.0

    # Build plain/rotated block-128 diagonal metric for stock baseline (matches r6).
    if row_mode != "ldlq":
        h_diag_blocks = []
        basis = torch.as_tensor(h128_matrix_np(), device=dev, dtype=torch.float64) if not bypass_h128 else None
        h64 = h_full.double()
        eye128 = torch.eye(BLOCK_SIZE, device=dev, dtype=torch.float64)
        for b in range(n_blk):
            lo, hi = b * BLOCK_SIZE, (b + 1) * BLOCK_SIZE
            blk = h64[lo:hi, lo:hi]
            rot = (basis.T @ blk @ basis) if basis is not None else blk
            tr_m = rot.diagonal().mean().clamp_min(1e-25)
            normed = rot / tr_m
            a_b = 0.5 * (eye128 + 0.5 * (normed + normed.T))
            h_diag_blocks.append(a_b.float())
        m_stock = torch.stack(h_diag_blocks, dim=0).contiguous()
        sc_flat, ss_flat = cuda_lib.encode_role(
            wf_work, m_stock, k=k, h16=False, bypass_h128=bypass_h128, n_cand=stock_n_cand, gsq=gsq
        )
        stock_c = sc_flat.reshape(rows, n_blk, 8 * k)
        stock_s = ss_flat.reshape(rows, n_blk)
        if row_mode in ("stock", "select"):
            s_dec_w = cuda_lib.decode_role(sc_flat, ss_flat, k=k, rows=rows, cols=cols, h16=False, bypass_h128=bypass_h128)
            stock_dec = cuda_lib.h16_transform(s_dec_w) if h16 else s_dec_w
        del m_stock, h_diag_blocks

    if row_mode != "stock":
        diag_list, proj_list, damp_used = (
            shared_mf if shared_mf is not None else metric_and_feedback_torch(h_full, use_h128_basis=(not bypass_h128))
        )
        fb_c = torch.empty((rows, n_blk, 8 * k), dtype=torch.uint8, device=dev)
        fb_s = torch.empty((rows, n_blk), dtype=torch.int16, device=dev)
        fb_dec_w = torch.empty_like(wf_work)
        err = torch.empty_like(wf_work)
        for b in reversed(range(n_blk)):
            off = b * BLOCK_SIZE
            stop = off + BLOCK_SIZE
            wb = wf_work[:, off:stop]
            tgt = clipped_target_torch(wb, err[:, stop:] if stop < cols else None, proj_list[b])
            cb, sb = cuda_lib.encode_role(
                tgt, diag_list[b], k=k, h16=False, bypass_h128=bypass_h128, n_cand=n_cand, gsq=gsq
            )
            vb = cuda_lib.decode_role(cb, sb, k=k, rows=rows, cols=BLOCK_SIZE, h16=False, bypass_h128=bypass_h128)
            fb_c[:, b, :] = cb.view(rows, 8 * k)
            fb_s[:, b] = sb.view(rows)
            fb_dec_w[:, off:stop] = vb
            err[:, off:stop] = vb.bfloat16().float() - wb
        fb_dec = cuda_lib.h16_transform(fb_dec_w) if h16 else fb_dec_w
        del fb_dec_w, err

    if row_mode == "stock":
        return (
            stock_c.reshape(rows * n_blk, 8 * k),
            stock_s.reshape(rows * n_blk),
            stock_dec,
            {"rows": rows, "ldlq_wins": 0, "stock_sse": 0.0, "selected_sse": 0.0, "damp_max": 0.0},
        )
    if row_mode == "ldlq":
        return (
            fb_c.reshape(rows * n_blk, 8 * k),
            fb_s.reshape(rows * n_blk),
            fb_dec,
            {"rows": rows, "ldlq_wins": rows, "stock_sse": 0.0, "selected_sse": 0.0, "damp_max": damp_used},
        )

    c_sel, s_sel, use, base, alt = select_rows_torch(
        (stock_c, stock_s, stock_dec),
        (fb_c, fb_s, fb_dec),
        panel_x,
        wf,
        h_fallback=h_full,
    )
    dec_sel = torch.where(use[:, None], fb_dec, stock_dec)
    return (
        c_sel.reshape(rows * n_blk, 8 * k),
        s_sel.reshape(rows * n_blk),
        dec_sel,
        {
            "rows": rows,
            "ldlq_wins": int(use.sum().item()),
            "stock_sse": float(base.sum().item()),
            "selected_sse": float(torch.minimum(base, alt).sum().item()),
            "damp_max": float(damp_used),
        },
    )


def merge_ldlq_stats(acc: Dict[str, Any], item: Dict[str, Any]) -> None:
    for key in ("rows", "ldlq_wins", "stock_sse", "selected_sse"):
        acc[key] = acc.get(key, 0.0 if "sse" in key else 0) + item[key]
    acc["damp_max"] = max(float(acc.get("damp_max", 0.0)), float(item["damp_max"]))
    tot_r = int(acc.get("rows", 0))
    acc["ldlq_win_rate"] = float(acc.get("ldlq_wins", 0)) / float(tot_r) if tot_r > 0 else 0.0


def encode_role_ldlq_batched(
    cuda_lib,
    w_batch_f32,
    h_batch,
    *,
    k: int,
    panels_x=None,
    h16: bool = False,
    bypass_h128: bool = False,
    n_cand: int = 3,
    stock_n_cand: int = 1,
    row_mode: str = "select",
    chol_mode: str = "fp32_fallback",
    shared_mf=None,
    gsq: bool = True,
) -> Tuple[Any, Any, Any, List[Dict[str, Any]]]:
    """Batched [B, rows, cols] LDLQ + whole-row select using exact per-expert metric layout (ZERO CUDA edits!).

    Key zero-kernel-edit layout trick matching gv/mih7_tqt_encode.cu:518 (`m_idx = i % metric_blocks`):
      - For LDLQ block b: transpose [B, rows, 128] -> [rows, B, 128] -> [rows*B, 128] and pass
        metric_blocks = B ([B, 128, 128]). Then block i = r*B + e has i % B == e (exact expert metric!).
      - For stock: transpose [B, rows, n_blk, 128] -> [rows, n_blk, B, 128] and pass
        metric_blocks = n_blk*B ([n_blk*B, 128, 128]). Then i % (n_blk*B) == cb*B + e (exact!).
      - Defers scale validation from every single launch to ONE batched check at the end of the batch!
    Returns (codes_u8 [B, rows*n_blk, 8*k], scales_i16 [B, rows*n_blk], decoded_f32 [B, rows, cols], per_expert_stats).
    """
    import torch

    if row_mode not in ("select", "ldlq", "stock"):
        raise ValueError(f"invalid row_mode={row_mode!r}")
    if h16 and row_mode == "select":
        raise ValueError("h16=True with row_mode='select' is forbidden (row mixing corrupts H16 groups); use tflag_mode='plain_h128' or row_mode='ldlq'/'stock'")
    if w_batch_f32.ndim != 3 or h_batch.ndim != 3:
        raise ValueError("w_batch_f32 and h_batch must be 3D [B, ...]")
    bsz, rows, cols = int(w_batch_f32.shape[0]), int(w_batch_f32.shape[1]), int(w_batch_f32.shape[2])
    if bsz < 1 or cols % BLOCK_SIZE != 0:
        raise ValueError(f"bad batched shape {tuple(w_batch_f32.shape)}")
    n_blk = cols // BLOCK_SIZE
    dev = w_batch_f32.device
    wf = w_batch_f32.contiguous().float()
    if h16:
        wf_work = torch.stack([cuda_lib.h16_transform(wf[e]) for e in range(bsz)], dim=0)
    else:
        wf_work = wf

    stock_c = stock_s = stock_dec = None
    fb_c = fb_s = fb_dec = None
    damp_used = 0.0

    # 1. Batched stock trajectory (single CUDA launch for all B experts!)
    if row_mode != "ldlq":
        basis, eye128 = _get_torch_basis_and_eye128(dev, torch.float32)
        h_f = h_batch.float()
        m_blocks_list = []
        for b in range(n_blk):
            lo, hi = b * BLOCK_SIZE, (b + 1) * BLOCK_SIZE
            blk = h_f[:, lo:hi, lo:hi]
            rot = (basis.T[None, :, :] @ blk @ basis[None, :, :]) if not bypass_h128 else blk
            tr_m = rot.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None].clamp_min(1e-25)
            normed = rot / tr_m
            a_b = 0.5 * (eye128[None, :, :] + 0.5 * (normed + normed.transpose(-2, -1)))
            m_blocks_list.append(a_b)  # [B, 128, 128]
        # [n_blk, B, 128, 128] -> [n_blk*B, 128, 128]
        m_stock = torch.stack(m_blocks_list, dim=0).reshape(n_blk * bsz, BLOCK_SIZE, BLOCK_SIZE).contiguous()
        w_stock_t = wf_work.reshape(bsz, rows, n_blk, BLOCK_SIZE).permute(1, 2, 0, 3).reshape(rows * n_blk * bsz, BLOCK_SIZE).contiguous()
        sc_t, ss_t = cuda_lib.encode_role(
            w_stock_t, m_stock, k=k, h16=False, bypass_h128=bypass_h128, n_cand=stock_n_cand, gsq=gsq, check_scales=False
        )
        stock_c = sc_t.view(rows, n_blk, bsz, 8 * k).permute(2, 0, 1, 3).contiguous()
        stock_s = ss_t.view(rows, n_blk, bsz).permute(2, 0, 1).contiguous()
        if row_mode in ("stock", "select"):
            sd_flat = cuda_lib.decode_role(
                stock_c.reshape(bsz * rows * n_blk, 8 * k),
                stock_s.reshape(bsz * rows * n_blk),
                k=k, rows=bsz * rows, cols=cols, h16=False, bypass_h128=bypass_h128,
            ).view(bsz, rows, cols)
            stock_dec = torch.stack([cuda_lib.h16_transform(sd_flat[e]) for e in range(bsz)], dim=0) if h16 else sd_flat
        del m_stock, w_stock_t, sc_t, ss_t, m_blocks_list

    # 2. Batched right-to-left block-128 LDLQ trajectory (B experts per block launch!)
    if row_mode != "stock":
        diag_list, proj_list, damp_used = (
            shared_mf if shared_mf is not None else metric_and_feedback_torch(h_batch, use_h128_basis=(not bypass_h128), chol_mode=chol_mode)
        )
        fb_c = torch.empty((bsz, rows, n_blk, 8 * k), dtype=torch.uint8, device=dev)
        fb_s = torch.empty((bsz, rows, n_blk), dtype=torch.int16, device=dev)
        fb_dec_w = torch.empty_like(wf_work)
        err = torch.empty_like(wf_work)
        for b in reversed(range(n_blk)):
            off = b * BLOCK_SIZE
            stop = off + BLOCK_SIZE
            wb = wf_work[:, :, off:stop]  # [B, rows, 128]
            if stop < cols and proj_list[b] is not None:
                fb = torch.bmm(err[:, :, stop:], proj_list[b])  # [B, rows, 128]
                w_norm = wb.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                fb_norm = fb.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                tgt = (wb - fb * (1.5 * w_norm / fb_norm).clamp(max=1.0)).contiguous()
            else:
                tgt = wb.contiguous()
            # Transpose [B, rows, 128] -> [rows, B, 128] so i % B == e in mih7_gsq_kernel!
            tgt_t = tgt.permute(1, 0, 2).reshape(rows * bsz, BLOCK_SIZE).contiguous()
            cb_t, sb_t = cuda_lib.encode_role(
                tgt_t, diag_list[b], k=k, h16=False, bypass_h128=bypass_h128, n_cand=n_cand, gsq=gsq, check_scales=False
            )
            vb_t = cuda_lib.decode_role(cb_t, sb_t, k=k, rows=rows * bsz, cols=BLOCK_SIZE, h16=False, bypass_h128=bypass_h128)
            cb = cb_t.view(rows, bsz, 8 * k).permute(1, 0, 2)
            sb = sb_t.view(rows, bsz).permute(1, 0)
            vb = vb_t.view(rows, bsz, BLOCK_SIZE).permute(1, 0, 2)
            fb_c[:, :, b, :] = cb
            fb_s[:, :, b] = sb
            fb_dec_w[:, :, off:stop] = vb
            err[:, :, off:stop] = vb.bfloat16().float() - wb
        fb_dec = torch.stack([cuda_lib.h16_transform(fb_dec_w[e]) for e in range(bsz)], dim=0) if h16 else fb_dec_w
        del fb_dec_w, err

    # Single batched scale check per batch (instead of 13,056 serial syncs/layer!)
    if row_mode == "stock":
        out_c = stock_c.reshape(bsz, rows * n_blk, 8 * k)
        out_s = stock_s.reshape(bsz, rows * n_blk)
        su16 = out_s.to(torch.int32) & 0xFFFF
        if int(((su16 == 0) | (su16 >= 0x7C00)).sum().item()) != 0:
            raise RuntimeError(f"invalid batched C2 scale emitted for k={k}")
        return out_c, out_s, stock_dec, [
            {"rows": rows, "ldlq_wins": 0, "stock_sse": 0.0, "selected_sse": 0.0, "damp_max": 0.0} for _ in range(bsz)
        ]

    if row_mode == "ldlq":
        out_c = fb_c.reshape(bsz, rows * n_blk, 8 * k)
        out_s = fb_s.reshape(bsz, rows * n_blk)
        su16 = out_s.to(torch.int32) & 0xFFFF
        if int(((su16 == 0) | (su16 >= 0x7C00)).sum().item()) != 0:
            raise RuntimeError(f"invalid batched C2 scale emitted for k={k}")
        return out_c, out_s, fb_dec, [
            {"rows": rows, "ldlq_wins": rows, "stock_sse": 0.0, "selected_sse": 0.0, "damp_max": float(damp_used)} for _ in range(bsz)
        ]

    # Whole-row selection per expert
    c_out = torch.empty((bsz, rows, n_blk, 8 * k), dtype=torch.uint8, device=dev)
    s_out = torch.empty((bsz, rows, n_blk), dtype=torch.int16, device=dev)
    d_out = torch.empty_like(wf)
    stats_list: List[Dict[str, Any]] = []
    for e in range(bsz):
        px_e = panels_x[e] if panels_x is not None else None
        ce, se, use, base, alt = select_rows_torch(
            (stock_c[e], stock_s[e], stock_dec[e]),
            (fb_c[e], fb_s[e], fb_dec[e]),
            px_e,
            wf[e],
            h_fallback=h_batch[e],
        )
        c_out[e] = ce
        s_out[e] = se
        d_out[e] = torch.where(use[:, None], fb_dec[e], stock_dec[e])
        stats_list.append({
            "rows": rows,
            "ldlq_wins": int(use.sum().item()),
            "stock_sse": float(base.sum().item()),
            "selected_sse": float(torch.minimum(base, alt).sum().item()),
            "damp_max": float(damp_used),
        })
    out_s = s_out.reshape(bsz, rows * n_blk)
    su16 = out_s.to(torch.int32) & 0xFFFF
    if int(((su16 == 0) | (su16 >= 0x7C00)).sum().item()) != 0:
        raise RuntimeError(f"invalid batched C2 scale emitted for k={k}")
    return c_out.reshape(bsz, rows * n_blk, 8 * k), out_s, d_out, stats_list


def transpose_to_expert_metric_layout_np(w_batch: np.ndarray) -> np.ndarray:
    """CPU reference verifying [B, rows, 128] -> [rows, B, 128] layout matching m_idx = i % B."""
    bsz, rows, cols = w_batch.shape
    assert cols == BLOCK_SIZE
    return np.ascontiguousarray(np.transpose(w_batch, (1, 0, 2)).reshape(rows * bsz, BLOCK_SIZE))


def transpose_from_expert_metric_layout_np(w_flat: np.ndarray, bsz: int, rows: int) -> np.ndarray:
    """Inverse of transpose_to_expert_metric_layout_np."""
    return np.ascontiguousarray(np.transpose(w_flat.reshape(rows, bsz, -1), (1, 0, 2)))


def compute_expert_role_fisher_np(
    x_e: np.ndarray,
    g_e: np.ndarray,
    grad_y_e: np.ndarray,
    wg_e: np.ndarray,
    wu_e: np.ndarray,
    wd_e: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytic 1-backward-pass per-expert output-row diagonal Fisher (sum_t grad_out^2).

    Shapes:
      x_e: [n_e, d_model], g_e: [n_e], grad_y_e: [n_e, d_model]
      wg_e: [d_ff, d_model], wu_e: [d_ff, d_model], wd_e: [d_model, d_ff]
    Returns:
      (h_out_gate [d_ff], h_out_up [d_ff], h_out_down [d_model]) in float64.
    """
    x = np.asarray(x_e, dtype=np.float64)
    g = np.asarray(g_e, dtype=np.float64)
    gy = np.asarray(grad_y_e, dtype=np.float64)
    wg = np.asarray(wg_e, dtype=np.float64)
    wu = np.asarray(wu_e, dtype=np.float64)
    wd = np.asarray(wd_e, dtype=np.float64)
    d_ff = int(wg.shape[0])
    d_model = int(wd.shape[0])
    if x.shape[0] == 0:
        return (
            np.zeros((d_ff,), dtype=np.float64),
            np.zeros((d_ff,), dtype=np.float64),
            np.zeros((d_model,), dtype=np.float64),
        )
    grad_down_e = g[:, None] * gy
    h_out_down = np.sum(grad_down_e * grad_down_e, axis=0)
    z_grad_e = g[:, None] * (gy @ wd)
    g_lin = x @ wg.T
    u_lin = x @ wu.T
    sig = 1.0 / (1.0 + np.exp(-np.clip(g_lin, -80.0, 80.0)))
    silu_g = g_lin * sig
    dsilu_g = sig * (1.0 + g_lin * (1.0 - sig))
    grad_up_e = z_grad_e * silu_g
    grad_gate_e = z_grad_e * u_lin * dsilu_g
    h_out_up = np.sum(grad_up_e * grad_up_e, axis=0)
    h_out_gate = np.sum(grad_gate_e * grad_gate_e, axis=0)
    return h_out_gate, h_out_up, h_out_down


def smooth_layer_role_fisher_np(h_out_mat: np.ndarray, prior_frac: float = 0.05) -> np.ndarray:
    """Empirical-Bayes Laplace floor on raw [n_exp, d_out] Fisher (preserves traffic*gate^2*KL units)."""
    arr = np.asarray(h_out_mat, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"expected 2D [n_exp, d_out] Fisher matrix, got {arr.shape}")
    pf = float(prior_frac)
    if not math.isfinite(pf) or pf < 0.0:
        raise ValueError(f"invalid prior_frac={prior_frac}")
    h_pool = np.mean(arr, axis=0, keepdims=True)
    if float(np.max(h_pool)) <= 0.0:
        h_pool = np.ones_like(h_pool)
    return arr + pf * h_pool


def compute_fisher_rco_cost(h_out_eff_sub: np.ndarray, row_quad_mse: np.ndarray, d_out: int) -> float:
    """Exact 2nd-order KL sensitivity scaled by (d_out / n_sub_rows) for divisor=32 vs 4 invariance."""
    h_sub = np.asarray(h_out_eff_sub, dtype=np.float64)
    q_sub = np.asarray(row_quad_mse, dtype=np.float64)
    if h_sub.shape != q_sub.shape or h_sub.ndim != 1:
        raise ValueError(f"mismatched shapes h_sub={h_sub.shape} q_sub={q_sub.shape}")
    n_sub = max(1, int(q_sub.shape[0]))
    scale = float(d_out) / float(n_sub)
    return max(1e-12, scale * float(np.sum(h_sub * q_sub)))
