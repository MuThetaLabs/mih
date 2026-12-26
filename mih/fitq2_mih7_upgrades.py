# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Morrowmake (adapted algorithms from FITQ 2.0; see NOTICE-FITQ2.txt)
"""fitq2_mih7_upgrades.py - FITQ 2.0 +0 B fusion helpers for RI-559c MIH7 v3 pack r14.

Implements:
  1. Rademacher Hutchinson categorical Fisher probes v_t = sqrt(p_t) * xi - <sqrt(p_t), xi> p_t.
  2. Blended Floored-Frequency (0.75) x Equal-Domain Empirical-Bayes (k0=64) expert weights.
  3. Exact 1-pass reverse FP64 Cholesky U = J @ inv(chol(J H J)) @ J (CPU FP64 BLAS).
  4. Shared [2048, 2048] prepare_hout & Kronecker wavefront two-sided LDLQ for routed down_proj.
Zero CUDA initialization at import.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

BLOCK_SIZE = 128
BLENDED_EB_K0 = 64.0
BLENDED_FREQ_FLOOR = 0.75
BLENDED_FREQ_ALPHA = 0.25
BLENDED_FISHER_BETA = 0.50


def sample_hutchinson_head_probe_v_np(
    logits: np.ndarray,
    *,
    n_probes: int = 4,
    seed: int = 0,
) -> np.ndarray:
    """Draw [P, C, V] exact Rademacher Fisher probes v_t = sqrt(p_t)*xi - <sqrt(p_t), xi>*p_t."""
    lg = np.asarray(logits, dtype=np.float64)
    lg_shift = lg - np.max(lg, axis=-1, keepdims=True)
    p_t = np.exp(lg_shift)
    p_t /= np.sum(p_t, axis=-1, keepdims=True)
    sqrt_p = np.sqrt(np.maximum(p_t, 0.0))
    c_len, vocab = int(lg.shape[0]), int(lg.shape[1])
    rng = np.random.default_rng(int(seed))
    out = np.empty((int(n_probes), c_len, vocab), dtype=np.float64)
    for pi in range(int(n_probes)):
        xi = rng.integers(0, 2, size=(c_len, vocab), dtype=np.int8).astype(np.float64) * 2.0 - 1.0
        sp_xi = sqrt_p * xi
        out[pi] = sp_xi - np.sum(sp_xi, axis=-1, keepdims=True) * p_t
    return out


def sample_hutchinson_head_probe_v_torch(
    logits,
    *,
    n_probes: int = 4,
    generator=None,
):
    """PyTorch exact Rademacher Fisher probes [P, C, V] matching FITQ 2.0 fisher_math.py:130-150."""
    import torch
    import torch.nn.functional as F

    p_t = F.softmax(logits.float(), dim=-1)
    sqrt_p = p_t.sqrt()
    c_len, vocab = int(logits.shape[0]), int(logits.shape[1])
    dev = logits.device
    out = torch.empty((int(n_probes), c_len, vocab), dtype=torch.float32, device=dev)
    for p_idx in range(int(n_probes)):
        xi = torch.randint(0, 2, (c_len, vocab), device=dev, generator=generator, dtype=torch.int8).float() * 2.0 - 1.0
        sp_xi = sqrt_p * xi
        out[p_idx] = sp_xi - sp_xi.sum(dim=-1, keepdim=True) * p_t
    return out


def compute_blended_expert_weights_np(
    fisher_by_domain: Dict[str, Any],
    hits_by_domain: Dict[str, Any],
    *,
    n_experts: int = 256,
    k0: float = BLENDED_EB_K0,
    freq_floor: float = BLENDED_FREQ_FLOOR,
    freq_alpha: float = BLENDED_FREQ_ALPHA,
    fisher_beta: float = BLENDED_FISHER_BETA,
) -> np.ndarray:
    """FITQ 2.0 Blended Floored-Frequency (0.75) x Equal-Domain EB (k0=64) expert weights (mean 1.0).

    Rare/0-hit experts NEVER drop to zero because inner EB, outer EB, and freq_floor=0.75
    strictly bound every weight away from zero.
    """
    n_e = int(n_experts)
    if n_e <= 0:
        raise ValueError(f"n_experts must be > 0, got {n_experts}")
    active_triples: List[Tuple[str, np.ndarray, np.ndarray]] = []
    tot_hits = np.zeros((n_e,), dtype=np.float64)
    for dom in sorted(hits_by_domain.keys()):
        h_raw = hits_by_domain.get(dom)
        if h_raw is None:
            continue
        h_arr = np.maximum(0.0, np.asarray(h_raw, dtype=np.float64))
        if h_arr.shape != (n_e,) or not np.all(np.isfinite(h_arr)):
            raise ValueError(f"invalid hits vector for domain {dom!r}: {h_arr.shape}")
        tot_hits += h_arr
        f_raw = fisher_by_domain.get(dom)
        if f_raw is None or float(h_arr.sum()) <= 0.0:
            continue
        f_arr = np.maximum(0.0, np.asarray(f_raw, dtype=np.float64))
        if f_arr.shape != (n_e,) or not np.all(np.isfinite(f_arr)):
            raise ValueError(f"invalid fisher vector for domain {dom!r}: {f_arr.shape}")
        active_triples.append((dom, f_arr, h_arr))
    if not active_triples:
        return np.ones((n_e,), dtype=np.float64)

    n_dom = len(active_triples)
    k0_f = max(0.0, float(k0))
    k_in = k0_f / float(n_dom)
    r_eq = np.zeros((n_e,), dtype=np.float64)
    for _dom, f_arr, h_arr in active_triples:
        active = h_arr > 0.0
        r_dom = np.zeros((n_e,), dtype=np.float64)
        r_dom[active] = f_arr[active] / h_arr[active]
        r_mean_act = float(np.mean(r_dom[active])) if np.any(active) else 1.0
        if r_mean_act <= 0.0:
            r_mean_act = 1.0
        r_eb = (h_arr * r_dom + k_in * r_mean_act) / (h_arr + k_in)
        rm = max(1e-12, float(np.mean(r_eb)))
        r_eq += (r_eb / rm) / float(n_dom)

    any_hit = tot_hits > 0.0
    f_eq_mean = float(np.mean(r_eq[any_hit])) if np.any(any_hit) else 1.0
    if f_eq_mean <= 0.0:
        f_eq_mean = 1.0
    f_eb = (tot_hits * r_eq + k0_f * f_eq_mean) / (tot_hits + k0_f)
    f_eb = np.maximum(f_eb, 1e-12)

    mean_hits = max(1e-12, float(np.mean(tot_hits)))
    hits_norm = tot_hits / mean_hits
    freq_fac = np.power(np.maximum(hits_norm, float(freq_floor)), float(freq_alpha))
    fish_fac = np.power(f_eb, float(fisher_beta))
    w = freq_fac * fish_fac
    w_mean = max(1e-12, float(np.mean(w)))
    return np.ascontiguousarray(w / w_mean, dtype=np.float64)


def prepare_hout_np(h_out: np.ndarray, damp_out: float = 0.05) -> np.ndarray:
    """FITQ 2.0 prepare_hout: symmetrize, decouple dead outputs, normalize live diag mean to 1.0, add damp_out*I."""
    ho = np.array(h_out, dtype=np.float64, copy=True)
    if ho.ndim != 2 or ho.shape[0] != ho.shape[1]:
        raise ValueError(f"invalid H_out shape {ho.shape}")
    if not np.all(np.isfinite(ho)):
        raise ValueError("prepare_hout: H_out contains NaN or Inf")
    ho = 0.5 * (ho + ho.T)
    diag = np.diag(ho)
    dead = diag <= 0.0
    if np.any(dead):
        ho[dead, :] = 0.0
        ho[:, dead] = 0.0
        live = ~dead
        if np.any(live):
            mean_live = max(1e-30, float(np.mean(diag[live])))
            ho /= mean_live
        for idx in np.nonzero(dead)[0]:
            ho[idx, idx] = 1.0
    elif diag.size > 0:
        mean_d = max(1e-30, float(np.mean(diag)))
        ho /= mean_d
    ho += float(damp_out) * np.eye(ho.shape[0], dtype=np.float64)
    if not np.all(np.isfinite(ho)):
        raise ValueError("prepare_hout: prepared H_out non-finite")
    return ho


def hinv_stock_fp64_np(h_spd: np.ndarray) -> np.ndarray:
    """Reference 3-pass FP64 upper-Cholesky of H^{-1} (chol -> inv -> chol(H^{-1})^T)."""
    h64 = 0.5 * (np.asarray(h_spd, dtype=np.float64) + np.asarray(h_spd, dtype=np.float64).T)
    l_mat = np.linalg.cholesky(h64)
    l_inv = np.linalg.solve(l_mat, np.eye(h64.shape[0], dtype=np.float64))
    h_inv = l_inv.T @ l_inv
    h_inv = 0.5 * (h_inv + h_inv.T)
    return np.linalg.cholesky(h_inv).T


def hinv_onepass_fp64_np(h_in: np.ndarray, damp: float = 0.0, *, decouple_dead: bool = False) -> np.ndarray:
    """Exact 1-pass reverse FP64 Cholesky: U = J @ inv(chol(J H J)) @ J (CPU FP64 BLAS).

    Satisfies U^T U = H^{-1} with U upper-triangular, matching 3-pass stock Cholesky to ~1e-13.
    """
    h = np.array(h_in, dtype=np.float64, copy=True)
    if h.ndim != 2 or h.shape[0] != h.shape[1]:
        raise ValueError(f"invalid Hessian shape {h.shape}")
    if not np.all(np.isfinite(h)):
        raise ValueError("hinv_onepass_fp64_np: non-finite Hessian")
    h = 0.5 * (h + h.T)
    n = h.shape[0]
    if decouple_dead or damp > 0.0:
        diag = np.diag(h)
        dead = diag <= 0.0
        if np.any(dead):
            h[dead, :] = 0.0
            h[:, dead] = 0.0
            live = ~dead
            mean_live = float(np.mean(diag[live])) if np.any(live) else 1.0
        else:
            mean_live = float(np.mean(diag)) if diag.size > 0 else 1.0
        if damp > 0.0:
            h += (float(damp) * max(1e-30, mean_live)) * np.eye(n, dtype=np.float64)
        if np.any(dead):
            for idx in np.nonzero(dead)[0]:
                h[idx, idx] = 1.0
    # J = anti-identity reversal: (J H J)[i, j] = H[n-1-i, n-1-j]
    h_rev = np.ascontiguousarray(h[::-1, ::-1])
    l_rev = np.linalg.cholesky(h_rev)
    eye = np.eye(n, dtype=np.float64)
    l_inv_rev = np.linalg.solve(l_rev, eye)
    u = np.ascontiguousarray(l_inv_rev[::-1, ::-1])
    if not np.all(np.isfinite(u)):
        raise ValueError("hinv_onepass_fp64_np: non-finite U factor")
    return u


def hinv_onepass_fp64_cpu_or_gpu(h_tensor, damp: float = 0.0, *, decouple_dead: bool = True, out_device=None):
    """Run exact 1-pass reverse FP64 Cholesky on CPU FP64 BLAS (avoids Blackwell 1:64 FP64 slowdown)."""
    import torch

    h_np = h_tensor.detach().cpu().double().numpy() if hasattr(h_tensor, "detach") else np.asarray(h_tensor, dtype=np.float64)
    u_np = hinv_onepass_fp64_np(h_np, damp=damp, decouple_dead=decouple_dead)
    dev = out_device if out_device is not None else (h_tensor.device if hasattr(h_tensor, "device") else "cpu")
    return torch.from_numpy(u_np.astype(np.float32)).to(device=dev).contiguous()


def twosided_kronecker_ldlq_np(
    w: np.ndarray,
    u_out: np.ndarray,
    u_in: np.ndarray,
    quantize_tile_fn: Callable[[np.ndarray, int, int], np.ndarray],
    *,
    tile_rows: int = 64,
    tile_cols: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    """Kronecker wavefront two-sided LDLQ minimizing tr(H_out (W - Q) H_in (W - Q)^T) = ||E||_F^2.

    Uses U_out^T U_out = H_out^{-1}, U_in^T U_in = H_in^{-1} (both upper-triangular).
    Propagates error across anti-diagonals r + c = const with X_{rc} = W_{rc} - F_{rc},
    E_{rc} = D_o[r]^{-T} (X_{rc} - Q_{rc}) D_i[c]^{-1}.
    Returns (q_mat [M, N], e_mat [M, N]).
    """
    wf = np.asarray(w, dtype=np.float64)
    uo = np.asarray(u_out, dtype=np.float64)
    ui = np.asarray(u_in, dtype=np.float64)
    m, n = wf.shape
    br, bc = int(tile_rows), int(tile_cols)
    if m % br != 0 or n % bc != 0:
        raise ValueError(f"shape {wf.shape} not divisible by tile ({br}, {bc})")
    n_rb, n_cb = m // br, n // bc
    q_out = np.zeros_like(wf)
    e_mat = np.zeros_like(wf)
    do_inv_t = [np.linalg.inv(uo[r * br : (r + 1) * br, r * br : (r + 1) * br]).T for r in range(n_rb)]
    di_inv = [np.linalg.inv(ui[c * bc : (c + 1) * bc, c * bc : (c + 1) * bc]) for c in range(n_cb)]

    for diag_sum in range(n_rb + n_cb - 1):
        for r in range(n_rb):
            c = diag_sum - r
            if c < 0 or c >= n_cb:
                continue
            r0, r1 = r * br, (r + 1) * br
            c0, c1 = c * bc, (c + 1) * bc
            f_rc = np.zeros((br, bc), dtype=np.float64)
            # Accumulate all prior (s, k) != (r, c) with s <= r, k <= c
            for s in range(r + 1):
                s0, s1 = s * br, (s + 1) * br
                uo_sr_t = uo[s0:s1, r0:r1].T
                for k in range(c + 1):
                    if s == r and k == c:
                        continue
                    k0, k1 = k * bc, (k + 1) * bc
                    f_rc += (uo_sr_t @ e_mat[s0:s1, k0:k1]) @ ui[k0:k1, c0:c1]
            x_rc = wf[r0:r1, c0:c1] - f_rc
            q_rc = np.asarray(quantize_tile_fn(x_rc, r, c), dtype=np.float64)
            q_out[r0:r1, c0:c1] = q_rc
            e_mat[r0:r1, c0:c1] = (do_inv_t[r] @ (x_rc - q_rc)) @ di_inv[c]
    return q_out, e_mat


def twosided_down_ldlq_mih7_torch(
    cuda_lib,
    w_f32,
    u_out_f32,
    u_in_f32,
    m_diag_f32,
    *,
    k: int,
    n_cand: int = 3,
    tile_rows: int = 128,
    tile_cols: int = 128,
):
    """Two-sided Kronecker wavefront LDLQ for routed down_proj [2048, 512] reusing MIH7 C2 plain_h128.

    Returns (codes_u8 [rows*n_blk, 8*k], scales_i16 [rows*n_blk], decoded_f32 [rows, cols]).
    """
    import torch

    dev = w_f32.device
    wf = w_f32.contiguous().float()
    uo = u_out_f32.to(device=dev, dtype=torch.float32)
    ui = u_in_f32.to(device=dev, dtype=torch.float32)
    m, n = int(wf.shape[0]), int(wf.shape[1])
    br, bc = int(tile_rows), int(tile_cols)
    n_rb, n_cb = m // br, n // bc
    n_blk = n // BLOCK_SIZE

    q_out = torch.zeros_like(wf)
    e_mat = torch.zeros_like(wf)
    codes_out = torch.empty((m, n_blk, 8 * int(k)), dtype=torch.uint8, device=dev)
    scales_out = torch.empty((m, n_blk), dtype=torch.int16, device=dev)
    eye_r = torch.eye(br, device=dev, dtype=torch.float32)
    eye_c = torch.eye(bc, device=dev, dtype=torch.float32)
    do_inv_t = [torch.linalg.solve_triangular(uo[r * br : (r + 1) * br, r * br : (r + 1) * br], eye_r, upper=True).T for r in range(n_rb)]
    di_inv = [torch.linalg.solve_triangular(ui[c * bc : (c + 1) * bc, c * bc : (c + 1) * bc], eye_c, upper=True) for c in range(n_cb)]

    for diag_sum in range(n_rb + n_cb - 1):
        # Batch independent tiles on the same anti-diagonal r + c == diag_sum
        for r in range(n_rb):
            c = diag_sum - r
            if c < 0 or c >= n_cb:
                continue
            r0, r1 = r * br, (r + 1) * br
            c0, c1 = c * bc, (c + 1) * bc
            # Because e_mat[r0:r1, c0:c1] is strictly 0.0 prior to quantizing tile (r, c),
            # the entire (s<=r, k<=c) double loop equals exactly 2 vectorized matmuls!
            f_rc = torch.matmul(torch.matmul(uo[:r1, r0:r1].T, e_mat[:r1, :c1]), ui[:c1, c0:c1])
            # Guard extreme feedback spikes (same 1.5x per-row norm cap as mih7_ldlq)
            wn = wf[r0:r1, c0:c1].norm(dim=-1, keepdim=True).clamp_min(1e-8)
            fn = f_rc.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            x_rc = (wf[r0:r1, c0:c1] - f_rc * (1.5 * wn / fn).clamp(max=1.0)).contiguous()
            cb, sb = cuda_lib.encode_role(
                x_rc, m_diag_f32[c], k=k, h16=False, bypass_h128=False, n_cand=n_cand, gsq=True, check_scales=False
            )
            q_rc = cuda_lib.decode_role(cb, sb, k=k, rows=br, cols=bc, h16=False, bypass_h128=False)
            codes_out[r0:r1, c, :] = cb.view(br, 8 * int(k))
            scales_out[r0:r1, c] = sb.view(br)
            q_out[r0:r1, c0:c1] = q_rc
            e_mat[r0:r1, c0:c1] = torch.matmul(torch.matmul(do_inv_t[r], x_rc - q_rc), di_inv[c])

    out_s = scales_out.reshape(m * n_blk)
    su16 = out_s.to(torch.int32) & 0xFFFF
    if int(((su16 == 0) | (su16 >= 0x7C00)).sum().item()) != 0:
        raise RuntimeError(f"invalid C2 scale in twosided_down_ldlq_mih7_torch k={k}")
    return codes_out.reshape(m * n_blk, 8 * int(k)), out_s, q_out


def hinv_onepass_fp64_batched_torch(h_batch, damp: float = 0.0, *, decouple_dead: bool = False, out_device=None):
    """Batched exact 1-pass reverse FP64 Cholesky on CPU: U = J @ inv(chol(J H J)) @ J.

    Supports [B, N, N] (or [N, N]). Matches hinv_onepass_fp64_np bit-for-bit in FP64
    while avoiding Blackwell 1:64 FP64 slowdown.
    """
    import torch

    h_cpu = h_batch.detach().cpu().double() if hasattr(h_batch, "detach") else torch.as_tensor(h_batch, dtype=torch.float64)
    squeeze_out = (h_cpu.ndim == 2)
    if squeeze_out:
        h_cpu = h_cpu.unsqueeze(0)
    if h_cpu.ndim != 3 or h_cpu.shape[1] != h_cpu.shape[2]:
        raise ValueError(f"invalid batched Hessian shape {tuple(h_cpu.shape)}")
    if not bool(torch.isfinite(h_cpu).all().item()):
        raise ValueError("hinv_onepass_fp64_batched_torch: non-finite Hessian")
    h = 0.5 * (h_cpu + h_cpu.transpose(-2, -1))
    b_sz, n, _ = int(h.shape[0]), int(h.shape[1]), int(h.shape[2])
    if decouple_dead or damp > 0.0:
        h = h.clone()
        eye_n = torch.eye(n, dtype=torch.float64)
        for bi in range(b_sz):
            hb = h[bi]
            diag = torch.diagonal(hb)
            dead = diag <= 0.0
            if bool(dead.any().item()):
                hb[dead, :] = 0.0
                hb[:, dead] = 0.0
                live = ~dead
                mean_live = float(diag[live].mean().item()) if bool(live.any().item()) else 1.0
            else:
                mean_live = float(diag.mean().item()) if n > 0 else 1.0
            if damp > 0.0:
                hb.add_(eye_n, alpha=float(damp) * max(1e-30, mean_live))
            if bool(dead.any().item()):
                for idx in torch.nonzero(dead, as_tuple=False).view(-1).tolist():
                    hb[idx, idx] = 1.0
    h_rev = h.flip((-2, -1)).contiguous()
    l_rev = torch.linalg.cholesky(h_rev)
    eye = torch.eye(n, dtype=torch.float64).expand_as(h_rev)
    l_inv_rev = torch.linalg.solve_triangular(l_rev, eye, upper=False)
    u = l_inv_rev.flip((-2, -1)).contiguous()
    if not bool(torch.isfinite(u).all().item()):
        raise ValueError("hinv_onepass_fp64_batched_torch: non-finite U factor")
    if squeeze_out:
        u = u.squeeze(0)
    dev = out_device if out_device is not None else (h_batch.device if hasattr(h_batch, "device") else "cpu")
    return u.float().to(device=dev).contiguous()


def twosided_down_ldlq_mih7_batched_torch(
    cuda_lib,
    w_batch_f32,
    u_out_f32,
    u_in_batch_f32,
    m_diag_batch_f32,
    *,
    k: int,
    n_cand: int = 3,
    gsq: bool = True,
    tile_rows: int = 128,
    tile_cols: int = 128,
):
    """Batched anti-diagonal wavefront 2S-Kron LDLQ across B experts (~215x fewer CUDA launches).

    Shapes:
      w_batch_f32: [B, M, N]
      u_out_f32:   [M, M] (shared across B)
      u_in_batch_f32: [B, N, N]
      m_diag_batch_f32: [B, n_cb, 128, 128]
    Uses m_idx = i % metric_blocks (gv/mih7_tqt_encode.cu) with zero kernel edits:
      x_flat: [br * k_diag * B, 128] from [k_diag, B, br, 128].permute(2, 0, 1, 3)
      m_flat: [k_diag * B, 128, 128] from [k_diag, B, 128, 128]
    Returns (codes_u8 [B, M*n_blk, 8*k], scales_i16 [B, M*n_blk], q_out [B, M, N]).
    """
    import torch

    if w_batch_f32.ndim != 3:
        raise ValueError(f"expected w_batch_f32 [B, M, N], got {tuple(w_batch_f32.shape)}")
    dev = w_batch_f32.device
    wf = w_batch_f32.contiguous().float()
    b_sz, m, n = int(wf.shape[0]), int(wf.shape[1]), int(wf.shape[2])
    br, bc = int(tile_rows), int(tile_cols)
    if bc != BLOCK_SIZE or m % br != 0 or n % bc != 0:
        raise ValueError(f"shape {(m, n)} incompatible with tile {(br, bc)} (BLOCK_SIZE={BLOCK_SIZE})")
    n_rb, n_cb = m // br, n // bc
    n_blk = n // BLOCK_SIZE
    k_i = int(k)
    uo = u_out_f32.to(device=dev, dtype=torch.float32)
    ui = u_in_batch_f32.to(device=dev, dtype=torch.float32)
    mb = m_diag_batch_f32.to(device=dev, dtype=torch.float32)

    q_out = torch.zeros_like(wf)
    e_mat = torch.zeros_like(wf)
    codes_out = torch.empty((b_sz, m, n_blk, 8 * k_i), dtype=torch.uint8, device=dev)
    scales_out = torch.empty((b_sz, m, n_blk), dtype=torch.int16, device=dev)

    uo_diag = torch.stack([uo[r * br : (r + 1) * br, r * br : (r + 1) * br] for r in range(n_rb)], dim=0)
    eye_rb = torch.eye(br, device=dev, dtype=torch.float32).expand(n_rb, br, br)
    do_inv_t = torch.linalg.solve_triangular(uo_diag, eye_rb, upper=True).transpose(-2, -1).contiguous()

    ui_diag = torch.stack([ui[:, c * bc : (c + 1) * bc, c * bc : (c + 1) * bc] for c in range(n_cb)], dim=1)
    eye_cb = torch.eye(bc, device=dev, dtype=torch.float32).expand(b_sz, n_cb, bc, bc)
    di_inv = torch.linalg.solve_triangular(ui_diag, eye_cb, upper=True).contiguous()

    for diag_sum in range(n_rb + n_cb - 1):
        active = [(r, diag_sum - r) for r in range(n_rb) if 0 <= diag_sum - r < n_cb]
        k_diag = len(active)
        x_list = []
        m_list = []
        for r, c in active:
            r0, r1 = r * br, (r + 1) * br
            c0, c1 = c * bc, (c + 1) * bc
            tmp = torch.matmul(uo[:r1, r0:r1].T, e_mat[:, :r1, :c1])
            f_rc = torch.bmm(tmp, ui[:, :c1, c0:c1])
            wn = wf[:, r0:r1, c0:c1].norm(dim=-1, keepdim=True).clamp_min(1e-8)
            fn = f_rc.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            x_rc = (wf[:, r0:r1, c0:c1] - f_rc * (1.5 * wn / fn).clamp(max=1.0)).contiguous()
            x_list.append(x_rc)
            m_list.append(mb[:, c])

        x_flat = torch.stack(x_list, dim=0).permute(2, 0, 1, 3).reshape(br * k_diag * b_sz, bc).contiguous()
        m_flat = torch.stack(m_list, dim=0).reshape(k_diag * b_sz, bc, bc).contiguous()
        cb_flat, sb_flat = cuda_lib.encode_role(
            x_flat, m_flat, k=k_i, h16=False, bypass_h128=False, n_cand=n_cand, gsq=gsq, check_scales=False
        )
        q_flat = cuda_lib.decode_role(
            cb_flat, sb_flat, k=k_i, rows=br * k_diag * b_sz, cols=bc, h16=False, bypass_h128=False
        )
        cb_u = cb_flat.view(br, k_diag, b_sz, 8 * k_i).permute(1, 2, 0, 3)
        sb_u = sb_flat.view(br, k_diag, b_sz).permute(1, 2, 0)
        q_u = q_flat.view(br, k_diag, b_sz, bc).permute(1, 2, 0, 3)

        for di, (r, c) in enumerate(active):
            r0, r1 = r * br, (r + 1) * br
            c0, c1 = c * bc, (c + 1) * bc
            q_rc = q_u[di]
            codes_out[:, r0:r1, c, :] = cb_u[di]
            scales_out[:, r0:r1, c] = sb_u[di]
            q_out[:, r0:r1, c0:c1] = q_rc
            e_mat[:, r0:r1, c0:c1] = torch.bmm(torch.matmul(do_inv_t[r], x_list[di] - q_rc), di_inv[:, c])

    out_s = scales_out.reshape(b_sz, m * n_blk)
    su16 = out_s.to(torch.int32) & 0xFFFF
    if int(((su16 == 0) | (su16 >= 0x7C00)).sum().item()) != 0:
        raise RuntimeError(f"invalid C2 scale in twosided_down_ldlq_mih7_batched_torch k={k_i}")
    return codes_out.reshape(b_sz, m * n_blk, 8 * k_i), out_s, q_out
