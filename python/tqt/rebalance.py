#!/usr/bin/env python3
"""QI1 — Weight Rebalancing Core: Shared-Expert Skeleton + Coupled SwiGLU + 2-Sided Rotation + Block-LDLQ.

All four transforms are modular, mathematically exact / invertible, and zero-weight-hashing:
  1. `SharedExpertSkeleton`: extracts top-`k_skel` shared basis matrices across all `E` MoE experts
     in a layer (`+0.0625 * k_skel` bpw amortized on Qwen4 `E=256`; computable ONCE per token at runtime!).
  2. Coupled SwiGLU (`compute_coupled_swiglu_scales`, `apply_coupled_swiglu_rebalance`): exact zero-bit diagonal rebalancing between `up_proj` and `down_proj`
     (`up[j,:] /= s[j]`, `down[:,j] *= s[j]`) equalizing row/column outlier norms with 0 runtime flops.
  3. `TwoSidedOrthogonalRotator`: exact power-of-two deterministic Hadamard-sign transforms `Q_L, Q_R`
     (`0` extra bits per weight) spreading both row-wise and cross-block column outliers onto the
     Gaussian rate-distortion frontier for TQT-c2.
  4. Block-128 LDLQ (`damp_and_factor_hessian`, `quantize_matrix_tqt_block_ldlq`): exact Hessian Cholesky `H = L D L^T` right-to-left block-128 error feedback
     feeding compensated targets into TQT-c2 (`kv=3, 4, 5`) + optional 0-bit Hessian scale refinement.

Scope of the evidence (honest boundary): the transforms are exact by construction (tests verify the invariances), and
synthetic-layer ablations show positive proxy gains. On real 40-layer Qwen4-35B-A3B weights, residual-based mixed-rate
rebalancing (2.6125 bpw) was FALSIFIED against uniform activation-salient quantization (exact KL 0.2408 vs 0.1798;
Suite C math 1/15) -> DROP for production weight packing; retained here for reproducibility and ablation studies.
Related real-weight evidence for the encoder itself: on 192 real Qwen4 expert matrices, n_cand = 5 candidate scales
gave +0.2555 dB SQNR over n_cand = 1 at 2.625 bpw.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from tqt.viterbi import BLOCK_SIZE, bpw_of, encode_blocks_c2


# ---------------------------------------------------------------------------
# 1. Shared-Expert Skeleton Decomposition (across E routed experts)
# ---------------------------------------------------------------------------


@dataclass
class SharedExpertSkeleton:
    """Layer-shared rank-`k_skel` inter-expert skeleton `W_e = sum_k alpha[e,k] B[k] + Delta_W_e`."""
    basis: np.ndarray        # [k_skel, H_out, H_in] float32 (stored in BF16 at deployment)
    coeffs: np.ndarray       # [E, k_skel] float32 (stored in FP16 at deployment)
    k_skel: int
    n_experts: int
    explained_var_frac: float

    @property
    def amortized_extra_bpw(self) -> float:
        if self.k_skel <= 0:
            return 0.0
        n_w = int(self.basis.shape[1] * self.basis.shape[2])
        # BF16 basis shared across E experts + FP16 per-expert scalar coeffs
        return (self.k_skel * 16.0) / float(self.n_experts) + (self.k_skel * 16.0) / float(n_w)

    def reconstruct_skeleton(self) -> np.ndarray:
        """Reconstruct `[E, H_out, H_in]` shared skeleton contribution."""
        if self.k_skel == 0:
            return np.zeros((self.n_experts, self.basis.shape[1], self.basis.shape[2]), dtype=np.float32)
        return np.tensordot(self.coeffs, self.basis, axes=([1], [0])).astype(np.float32)


def round_bf16_f32(x: np.ndarray) -> np.ndarray:
    """Bit-exact IEEE-754 round-to-nearest-even float32 -> BF16 -> float32."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    u_r = (u + rounding_bias) & np.uint32(0xFFFF0000)
    return u_r.view(np.float32)


def fit_shared_expert_skeleton(
    experts_w: np.ndarray, k_skel: int = 1, simulate_bf16_storage: bool = True
) -> Tuple[SharedExpertSkeleton, np.ndarray]:
    """Fit exact top-`k_skel` shared expert basis across `experts_w [E, H_out, H_in]` via Gram eigendecomposition.

    Uses the `E x E` Gram matrix `G = X X^T` (tiny `256 x 256` even on full Qwen4-35B-A3B!), avoiding any
    huge `[E, H_out*H_in]` SVD allocation. Rounds stored basis to BF16 and coeffs to FP16 when
    `simulate_bf16_storage=True` so residual quantization sees the exact deployed skeleton.
    Returns `(skeleton, residual_experts_w)`.
    """
    w = np.ascontiguousarray(experts_w, dtype=np.float32)
    E, H_out, H_in = w.shape
    k = max(0, min(int(k_skel), E))
    if k == 0:
        sk = SharedExpertSkeleton(
            basis=np.zeros((0, H_out, H_in), dtype=np.float32),
            coeffs=np.zeros((E, 0), dtype=np.float32),
            k_skel=0,
            n_experts=E,
            explained_var_frac=0.0,
        )
        return sk, w.copy()

    X = w.reshape(E, -1).astype(np.float64)
    total_energy = float(np.sum(X * X))
    G = X @ X.T  # [E, E] symmetric PSD
    evals, evecs = np.linalg.eigh(G)
    order = np.argsort(evals)[::-1][:k]
    evals_k = np.maximum(evals[order], 0.0)
    U_k = evecs[:, order]  # [E, k]

    # Basis B_j = (U_k[:, j]^T X) / sqrt(evals_k[j]) -> unit Frobenius norm
    basis_f64 = np.zeros((k, X.shape[1]), dtype=np.float64)
    coeffs_f64 = np.zeros((E, k), dtype=np.float64)
    for j in range(k):
        if evals_k[j] > 1e-24:
            sv = math.sqrt(float(evals_k[j]))
            bj = (U_k[:, j] @ X) / sv
            basis_f64[j] = bj
            coeffs_f64[:, j] = U_k[:, j] * sv

    basis_store = round_bf16_f32(basis_f64.astype(np.float32)) if simulate_bf16_storage else basis_f64.astype(np.float32)
    coeffs_store = coeffs_f64.astype(np.float16).astype(np.float32) if simulate_bf16_storage else coeffs_f64.astype(np.float32)
    recon = coeffs_store.astype(np.float64) @ basis_store.astype(np.float64)
    resid = (X - recon).reshape(E, H_out, H_in).astype(np.float32)
    expl = float(np.sum(recon * recon)) / max(total_energy, 1e-30)
    sk = SharedExpertSkeleton(
        basis=basis_store.reshape(k, H_out, H_in),
        coeffs=coeffs_store,
        k_skel=k,
        n_experts=E,
        explained_var_frac=round(expl, 6),
    )
    return sk, resid


# ---------------------------------------------------------------------------
# 2. Exact Coupled SwiGLU Diagonal Rebalancing (0 extra bits, 0 extra flops)
# ---------------------------------------------------------------------------


def compute_coupled_swiglu_scales(
    w_up: np.ndarray, w_down: np.ndarray, *, power: float = 0.5, clip_range: Tuple[float, float] = (0.25, 4.0)
) -> np.ndarray:
    """Compute exact zero-bit diagonal rebalancing vector `s [H_ff]` between `up_proj [H_ff, H_emb]`
    and `down_proj [H_emb, H_ff]`: `up'[j,:] = up[j,:] / s[j]`, `down'[:,j] = down[:,j] * s[j]`.

    Exact SwiGLU invariance: `down' @ (SiLU(gate @ x) * (up' @ x)) == down @ (SiLU(gate @ x) * (up @ x))`!
    """
    up_norm = np.sqrt(np.mean(w_up.astype(np.float64) ** 2, axis=1)) + 1e-8      # [H_ff]
    dn_norm = np.sqrt(np.mean(w_down.astype(np.float64) ** 2, axis=0)) + 1e-8    # [H_ff]
    ratio = (up_norm / dn_norm) ** float(power)
    s = np.clip(ratio, float(clip_range[0]), float(clip_range[1])).astype(np.float32)
    return s


def apply_coupled_swiglu_rebalance(w_up: np.ndarray, w_down: np.ndarray, s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return `(up / s[:, None], down * s[None, :])`."""
    return (w_up / s[:, None]).astype(np.float32), (w_down * s[None, :]).astype(np.float32)


def verify_coupled_swiglu_invariance(w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray, s: np.ndarray, seed: int = 7) -> float:
    """Verify exact SwiGLU functional equivalence before/after diagonal rebalancing (`max abs diff`)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 0.5, size=(16, w_gate.shape[1])).astype(np.float64)
    def _mlp(g, u, d):
        gx = x @ g.astype(np.float64).T
        sig = 1.0 / (1.0 + np.exp(-gx))
        h = (gx * sig) * (x @ u.astype(np.float64).T)
        return h @ d.astype(np.float64).T

    y0 = _mlp(w_gate, w_up, w_down)
    u2, d2 = apply_coupled_swiglu_rebalance(w_up, w_down, s)
    y1 = _mlp(w_gate, u2, d2)
    return float(np.max(np.abs(y0 - y1)))


# ---------------------------------------------------------------------------
# 3. Two-Sided Fast Orthogonal Hadamard-Sign Rotation (0 extra bits!)
# ---------------------------------------------------------------------------


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def fwht_last_axis_f64(x: np.ndarray) -> np.ndarray:
    """Normalized orthogonal FWHT along the last axis (power-of-2 length `N`, `H^T H = I`)."""
    n = x.shape[-1]
    assert _is_pow2(n), f"FWHT length {n} must be a power of 2"
    y = x.astype(np.float64, copy=True)
    length = 1
    while length < n:
        y2 = y.reshape(*y.shape[:-1], n // (2 * length), 2, length)
        a = y2[..., 0, :].copy()
        b = y2[..., 1, :].copy()
        y2[..., 0, :] = a + b
        y2[..., 1, :] = a - b
        length <<= 1
    return y / math.sqrt(float(n))


class TwoSidedOrthogonalRotator:
    """Deterministic orthogonal transforms `Q_L = H_{H_out} diag(s_L)`, `Q_R = H_{H_in} diag(s_R)`.

    Forward weight transform: `W_rot = Q_L @ W @ Q_R^T` (zero extra bits: derived from 64-bit seed!).
    Inverse weight transform: `W = Q_L^T @ W_rot @ Q_R`.
    Hessian transform: `H_rot = Q_R @ H @ Q_R^T`.
    """

    def __init__(self, h_out: int, h_in: int, seed: int = 20261205):
        assert _is_pow2(h_out) and _is_pow2(h_in)
        self.h_out = int(h_out)
        self.h_in = int(h_in)
        rng = np.random.default_rng(seed)
        self.s_left = np.where(rng.integers(0, 2, size=h_out) == 0, 1.0, -1.0).astype(np.float64)
        self.s_right = np.where(rng.integers(0, 2, size=h_in) == 0, 1.0, -1.0).astype(np.float64)

    def forward_weight(self, w: np.ndarray) -> np.ndarray:
        """Compute `Q_L @ W @ Q_R^T` (supports `[H_out, H_in]` or `[E, H_out, H_in]`)."""
        # Right multiply by Q_R^T = diag(s_R) H_in -> apply s_R then FWHT along last axis!
        # Wait: (W @ Q_R^T) = (W @ diag(s_R) @ H_in) since H_in^T = H_in and Q_R = H_in diag(s_R) -> Q_R^T = diag(s_R) H_in!
        # Let's check: Q_R @ v = H_in (s_R * v). Then Q_R^T @ u = s_R * (H_in u).
        # For row vector w_row: w_row @ Q_R^T = (Q_R @ w_row^T)^T = fwht(s_R * w_row)!
        t = fwht_last_axis_f64(w.astype(np.float64) * self.s_right)
        # Left multiply by Q_L = H_out diag(s_L): along axis -2 -> transpose last two, apply s_L & fwht, transpose back
        t = np.swapaxes(t, -2, -1)
        t = fwht_last_axis_f64(t * self.s_left)
        return np.swapaxes(t, -2, -1)

    def inverse_weight(self, w_rot: np.ndarray) -> np.ndarray:
        """Exact inverse `Q_L^T @ W_rot @ Q_R`."""
        # Undo left Q_L: multiply by Q_L^T = diag(s_L) H_out
        t = np.swapaxes(w_rot.astype(np.float64), -2, -1)
        t = fwht_last_axis_f64(t) * self.s_left
        t = np.swapaxes(t, -2, -1)
        # Undo right Q_R^T: multiply by Q_R = H_in diag(s_R) -> for row vector: fwht(row) * s_R!
        return fwht_last_axis_f64(t) * self.s_right

    def forward_hessian(self, H: np.ndarray) -> np.ndarray:
        """Compute `H_rot = Q_R @ H @ Q_R^T` (`[H_in, H_in]`)."""
        # Right: H @ Q_R^T -> fwht(H * s_R)
        t = fwht_last_axis_f64(H.astype(np.float64) * self.s_right)
        # Left: Q_R @ t -> transpose, fwht(t^T * s_R), transpose
        t = fwht_last_axis_f64(t.T * self.s_right).T
        return 0.5 * (t + t.T)


# ---------------------------------------------------------------------------
# 4. Exact Hessian-Aware Block-LDLQ Integrated with TQT-c2 (kv=3, 4, 5)
# ---------------------------------------------------------------------------


def damp_and_factor_hessian(H: np.ndarray, damp_frac: float = 0.01) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute damped Hessian `H_d`, exact lower Cholesky `L_chol` (`H_d = L_chol L_chol^T`),
    and unit-lower-triangular `L_unit` (`H_d = L_unit D L_unit^T`)."""
    Hd = 0.5 * (H.astype(np.float64) + H.astype(np.float64).T)
    diag_mean = float(np.mean(np.diag(Hd)))
    eps = max(float(damp_frac) * diag_mean, 1e-6)
    Hd = Hd + eps * np.eye(Hd.shape[0], dtype=np.float64)
    # Escalate damping gracefully if ill-conditioned
    for _ in range(6):
        try:
            L_chol = np.linalg.cholesky(Hd)
            break
        except np.linalg.LinAlgError:
            eps *= 10.0
            Hd = Hd + eps * np.eye(Hd.shape[0], dtype=np.float64)
    else:
        raise np.linalg.LinAlgError("Failed to Cholesky-factor damped Hessian")
    d_sqrt = np.diag(L_chol)
    L_unit = L_chol / d_sqrt[None, :]
    return Hd, L_chol, L_unit


def quantize_matrix_tqt_block_ldlq(
    w_mat: np.ndarray,
    H: np.ndarray,
    *,
    kv: int,
    n_cand: int = 1,
    damp_frac: float = 0.01,
    use_hscale_refine: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize `[H_out, H_in]` (`H_in % 128 == 0`) with exact right-to-left Block-128 LDLQ + TQT-c2.

    Minimizes `tr((W - W_hat) H (W - W_hat)^T) = ||(W - W_hat) L_chol||_F^2`:
      Partition columns into `B = H_in // 128` blocks `b = B-1, ..., 0`.
      At block `b`, all blocks `i > b` are already quantized with known error `eta_i = W_i - W_hat_i`.
      Compensated target: `W_tilde_b = W_b + (sum_{i>b} eta_i L_{i,b}) L_{b,b}^{-1}`.
      Encode `W_tilde_b` via TQT-c2 (`kv`, `n_cand`) with optional 0-bit Hessian scale refinement
      under local Cholesky block `L_chol[b, b]`!
    """
    H_out, H_in = w_mat.shape
    assert H_in % BLOCK_SIZE == 0, f"H_in={H_in} must be divisible by {BLOCK_SIZE}"
    n_blk = H_in // BLOCK_SIZE
    _, L_chol, L_unit = damp_and_factor_hessian(H, damp_frac=damp_frac)

    W = w_mat.astype(np.float64, copy=True)
    W_hat = np.zeros_like(W, dtype=np.float64)
    codes_all = np.zeros((H_out, n_blk, 8 * kv), dtype=np.uint8)
    scales_all = np.zeros((H_out, n_blk), dtype=np.uint16)

    for b in range(n_blk - 1, -1, -1):
        c0 = b * BLOCK_SIZE
        c1 = c0 + BLOCK_SIZE
        target_b = W[:, c0:c1].copy()
        if b < n_blk - 1:
            # Known error from already-quantized blocks [c1 : H_in]
            eta_right = W[:, c1:] - W_hat[:, c1:]                     # [H_out, H_in - c1]
            L_rb = L_unit[c1:, c0:c1]                                 # [H_in - c1, 128]
            L_bb = L_unit[c0:c1, c0:c1]                               # [128, 128] unit lower-tri
            # Solve delta @ L_bb = eta_right @ L_rb  <=>  L_bb.T @ delta.T = (eta_right @ L_rb).T
            rhs = (eta_right @ L_rb).T
            comp = np.linalg.solve(L_bb.T, rhs).T
            target_b = target_b + comp

        h_bb = L_chol[c0:c1, c0:c1] if use_hscale_refine else None
        cb, sb, wb_hat = encode_blocks_c2(target_b.astype(np.float32), kv=kv, n_cand=n_cand, rot=True, h_chol_bb=h_bb)
        codes_all[:, b, :] = cb
        scales_all[:, b] = sb
        W_hat[:, c0:c1] = wb_hat.astype(np.float64)

    return codes_all, scales_all, W_hat.astype(np.float32)


def hessian_proxy_loss(w_orig: np.ndarray, w_hat: np.ndarray, H: np.ndarray) -> Dict[str, float]:
    """Compute exact unweighted rel-MSE, SQNR dB, and Hessian-weighted proxy loss `tr(dW H dW^T) / tr(W H W^T)`."""
    w0 = w_orig.astype(np.float64)
    dw = w_hat.astype(np.float64) - w0
    w2 = float(np.sum(w0 * w0))
    d2 = float(np.sum(dw * dw))
    rel_mse = d2 / max(w2, 1e-30)
    sqnr = -10.0 * math.log10(max(rel_mse, 1e-30))

    Hf = H.astype(np.float64)
    num_h = float(np.sum((dw @ Hf) * dw))
    den_h = float(np.sum((w0 @ Hf) * w0))
    h_rel_mse = max(0.0, num_h) / max(den_h, 1e-30)
    h_sqnr = -10.0 * math.log10(max(h_rel_mse, 1e-30))
    return {
        "rel_mse": round(rel_mse, 6),
        "sqnr_db": round(sqnr, 3),
        "h_rel_mse": round(h_rel_mse, 6),
        "h_sqnr_db": round(h_sqnr, 3),
        "out_rel_l2": round(math.sqrt(h_rel_mse), 6),
    }


def qi1_40l_qwen4_sizing(kv: int, k_skel: int = 1) -> Dict[str, Any]:
    """Exact 40-layer Qwen4-35B-A3B packed byte accounting for QI1 (zero weight hashing)."""
    n_layers, n_exp, h_emb, h_ff = 40, 256, 2048, 512
    n_params_40l = n_layers * n_exp * 3 * h_emb * h_ff
    n_blk_40l = n_params_40l // BLOCK_SIZE
    tqt_bytes = n_blk_40l * (8 * kv + 2)
    skel_bytes = n_layers * 3 * k_skel * (h_emb * h_ff * 2 + n_exp * 2)  # BF16 basis + FP16 coeffs
    tot_bytes = tqt_bytes + skel_bytes
    eff_bpw = tot_bytes * 8.0 / float(n_params_40l)
    gib = 1024.0**3
    return {
        "kv": kv,
        "k_skel": k_skel,
        "base_tqt_bpw": bpw_of(kv),
        "effective_bpw": round(eff_bpw, 4),
        "tqt_40l_gib": round(tqt_bytes / gib, 3),
        "skeleton_40l_gib": round(skel_bytes / gib, 3),
        "total_40l_gib": round(tot_bytes / gib, 3),
        "smaller_than_ud_iq2_xxs_8p67_gib": bool((tot_bytes / gib) < 8.67),
    }
