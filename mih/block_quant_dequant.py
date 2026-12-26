#!/usr/bin/env python3
"""block_quant_dequant.py - Exact GGML block quant/dequant, trunk byte ledger, FP64 online KL & C2 k=1..8 codec.

Implements:
  - Exact byte accounting for Qwen4 trunk classes matching RI-559 SPEC.md:31-43
    (4544544bbb -> 1,750,439,424 B, 4654665bbb -> 1,924,613,632 B,
     4665666bbb -> 2,112,275,968 B, 6686886bbb -> 2,528,564,736 B).
  - Exact block quant/dequant simulation for Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, and IQ4_NL
    (NumPy reference + fast PyTorch/CUDA tensor path).
  - Exact online FP64 full-vocabulary forward KL scorer (256-row chunks, vocab=248,320,
    max(0, sum(exp(lp)*(lp-lq)))), matching QuantMark official SPEC.md sections 2-5.
  - Exact two-pass 1024-state circular C2 trellis encoder/decoder for k=1..8 plus
    1-sweep shrunk GSQ and optional H16 output Hadamard (matching check_ri559.py).
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Exact 1/16-bpw rates matching check_ri559.py:151
RATE_16TH_BPW: Dict[str, int] = {
    "3": 55,   # Q3_K = 110 B / 256 weights = 3.4375 bpw = 55/16
    "4": 72,   # Q4_K / IQ4_NL = 144 B / 256 or 18 B / 32 = 4.5 bpw
    "5": 88,   # Q5_K = 176 B / 256 = 5.5 bpw
    "6": 105,  # Q6_K = 210 B / 256 = 6.5625 bpw
    "8": 136,  # Q8_0 = 34 B / 32 = 8.5 bpw
    "b": 256,  # BF16 = 16 bpw
}
TRUNK_CLASSES: Tuple[str, ...] = (
    "emb", "head", "HC", "GDN", "QSA", "QSA_O", "shared", "PLE_side", "router", "small"
)
BLOCK_BYTES_PER_256: Dict[str, int] = {
    "3": 110,  # Q3_K
    "4": 144,  # Q4_K (IQ4_NL is 18 B per 32 == 144 B per 256)
    "5": 176,  # Q5_K
    "6": 210,  # Q6_K
    "8": 272,  # Q8_0 is 34 B per 32 == 272 B per 256
    "b": 512,  # BF16
}
TRUNK_META_RESERVE = 65_536

# Standard GGML IQ4_NL 16-entry nonlinear quantization codebook
KVALUES_IQ4NL = np.array(
    [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113],
    dtype=np.float32,
)

# Signed H128 mask (bit i set -> -1) matching RI-553/RI-559 wire
H128_SIGN_MASK: Tuple[int, int, int, int] = (0xE46A0359, 0x42F85949, 0xA4C63BBB, 0x49F250A9)
H128_SIGN_NP = 1.0 - 2.0 * np.unpackbits(
    np.array(H128_SIGN_MASK, dtype="<u4").view(np.uint8), bitorder="little"
).astype(np.float64)


def classify_text_tensor(name: str) -> str:
    """Classify Qwen4 tensor name identically to check_ri559.py:152-165."""
    if name.startswith("mtp"):
        return "mtp"
    if "visual" in name:
        return "visual"
    if "mlp.experts." in name:
        return "routed"
    if "ple_embedding" in name:
        return "ple_index" if "shard_" not in name else "ple_table"
    if "embed_tokens" in name:
        return "emb"
    if "lm_head" in name:
        return "head"
    if "mix_weight" in name:
        return "HC"
    if any(v in name for v in ("in_proj_qkv", "in_proj_z", "out_proj")):
        return "GDN"
    if "self_attn" in name and "_proj" in name:
        return "QSA_O" if ".o_proj." in name else "QSA"
    if ".shared_expert." in name:
        return "shared"
    if "ple." in name:
        return "PLE_side"
    if ".mlp." in name:
        return "router"
    return "small"


def is_qsa_indexer_proj(name: str) -> bool:
    """Match exact Qwen4 QSA indexer.index_qk_proj tensors (10 tensors = 26,214,400 B BF16, excluding MTP)."""
    return (not name.startswith("mtp")) and (".indexer.index_qk_proj." in name)


def classify_trunk_loo_tensor(name: str) -> str:
    """Trunk LOO classifier splitting QSA_IDX (index_qk_proj) cleanly from QSA q/k/v_proj."""
    if is_qsa_indexer_proj(name):
        return "QSA_IDX"
    return classify_text_tensor(name)


def compute_trunk_bytes(
    tensor_shapes: Dict[str, Sequence[int]],
    plan_code: str,
) -> Dict[str, Any]:
    """Compute exact 256-B-aligned trunk allocation bytes per class + 65,536 B directory."""
    if len(plan_code) != len(TRUNK_CLASSES):
        raise ValueError(f"plan_code {plan_code!r} must have length {len(TRUNK_CLASSES)}")
    detail = dict(zip(TRUNK_CLASSES, plan_code))
    cost: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    for name, shape in tensor_shapes.items():
        cls = classify_text_tensor(name)
        if cls not in detail:
            continue
        fmt = detail[cls]
        n = math.prod(int(s) for s in shape)
        last = int(shape[-1])
        if fmt != "b":
            req = 32 if fmt == "8" else 256
            if last % req != 0:
                raise ValueError(f"tensor {name} last dim {last} not divisible by {req} for fmt={fmt}")
        nb = (n * RATE_16TH_BPW[fmt]) // 128
        cost[cls] += ((nb + 255) // 256) * 256
        counts[cls] += 1
    total = int(sum(cost.values()) + TRUNK_META_RESERVE)
    return {
        "plan": plan_code,
        "total_bytes": total,
        "total_gib": round(total / float(1 << 30), 6),
        "meta_reserve_bytes": TRUNK_META_RESERVE,
        "by_class_bytes": {c: int(cost[c]) for c in TRUNK_CLASSES},
        "by_class_tensors": {c: int(counts[c]) for c in TRUNK_CLASSES},
    }


def _round_fp16_np(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float16).astype(np.float32)


def _quant_dequant_q8_0_np(arr: np.ndarray) -> np.ndarray:
    orig_shape = arr.shape
    x = np.asarray(arr, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(x), axis=1, keepdims=True)
    d = _round_fp16_np(amax / 127.0)
    inv_d = np.where(d > 0.0, 1.0 / d, 0.0)
    q = np.clip(np.rint(x * inv_d), -127, 127).astype(np.float32)
    return (q * d).reshape(orig_shape)


def _quant_dequant_iq4nl_np(arr: np.ndarray) -> np.ndarray:
    """Exact IQ4_NL block quant/dequant (18 B per 32 weights, standard kvalues_iq4nl codebook)."""
    orig_shape = arr.shape
    x = np.asarray(arr, dtype=np.float32).reshape(-1, 32)
    # Match llama.cpp scale heuristic: signed max magnitude normalized against -127
    idx_max = np.argmax(np.abs(x), axis=1)
    max_val = x[np.arange(x.shape[0]), idx_max]
    d = _round_fp16_np(max_val / -127.0)[:, None]
    inv_d = np.where(np.abs(d) > 0.0, 1.0 / d, 0.0)
    scaled = x * inv_d
    # Nearest entry in 16-value nonlinear codebook
    diffs = np.abs(scaled[:, :, None] - KVALUES_IQ4NL[None, None, :])
    code_idx = np.argmin(diffs, axis=2)
    return (KVALUES_IQ4NL[code_idx] * d).reshape(orig_shape)


def _quant_dequant_kblock_asym_np(arr: np.ndarray, *, bits: int) -> np.ndarray:
    """Exact asymmetric super-block K-quant simulation (Q4_K: 4b, Q5_K: 5b, Q3_K: 3b-sym-like).

    Each 256-weight super-block has 8 sub-blocks of 32 weights with 6-bit quantized scale & min
    scaled by FP16 super-block d and dmin (matching GGML K-quant structure).
    """
    orig_shape = arr.shape
    x = np.asarray(arr, dtype=np.float32).reshape(-1, 8, 32)
    qmax = float((1 << bits) - 1)
    smin = np.min(x, axis=2)
    smax = np.max(x, axis=2)
    # Non-positive min convention for asymmetric Q4_K / Q5_K
    mins = np.maximum(0.0, -smin)
    scales = (smax + mins) / qmax
    # Super-block FP16 d / dmin + 6-bit quantized sub-block scale/min
    d_sup = _round_fp16_np(np.max(scales, axis=1, keepdims=True) / 63.0)
    dmin_sup = _round_fp16_np(np.max(mins, axis=1, keepdims=True) / 63.0)
    inv_ds = np.where(d_sup > 0.0, 1.0 / d_sup, 0.0)
    inv_dm = np.where(dmin_sup > 0.0, 1.0 / dmin_sup, 0.0)
    q_sc = np.clip(np.rint(scales * inv_ds), 0.0, 63.0)
    q_mn = np.clip(np.rint(mins * inv_dm), 0.0, 63.0)
    eff_sc = (q_sc * d_sup)[:, :, None]
    eff_mn = (q_mn * dmin_sup)[:, :, None]
    inv_eff = np.where(eff_sc > 0.0, 1.0 / eff_sc, 0.0)
    q = np.clip(np.rint((x + eff_mn) * inv_eff), 0.0, qmax)
    return (q * eff_sc - eff_mn).reshape(orig_shape)


def _quant_dequant_q6_k_np(arr: np.ndarray) -> np.ndarray:
    """Exact Q6_K super-block simulation (256 weights = 16 sub-blocks of 16, int8 sub-scales, 6-bit signed)."""
    orig_shape = arr.shape
    x = np.asarray(arr, dtype=np.float32).reshape(-1, 16, 16)
    amax = np.max(np.abs(x), axis=2)
    scales = amax / 31.0
    d_sup = _round_fp16_np(np.max(scales, axis=1, keepdims=True) / 127.0)
    inv_ds = np.where(d_sup > 0.0, 1.0 / d_sup, 0.0)
    q_sc = np.clip(np.rint(scales * inv_ds), -127.0, 127.0)
    eff_sc = (q_sc * d_sup)[:, :, None]
    inv_eff = np.where(np.abs(eff_sc) > 0.0, 1.0 / eff_sc, 0.0)
    q = np.clip(np.rint(x * inv_eff), -32.0, 31.0)
    return (q * eff_sc).reshape(orig_shape)


def _quant_dequant_q3_k_np(arr: np.ndarray) -> np.ndarray:
    """Exact Q3_K super-block simulation (256 weights = 16 sub-blocks of 16, 6-bit signed scales, 3-bit signed)."""
    orig_shape = arr.shape
    x = np.asarray(arr, dtype=np.float32).reshape(-1, 16, 16)
    amax = np.max(np.abs(x), axis=2)
    scales = amax / 3.0
    d_sup = _round_fp16_np(np.max(scales, axis=1, keepdims=True) / 31.0)
    inv_ds = np.where(d_sup > 0.0, 1.0 / d_sup, 0.0)
    q_sc = np.clip(np.rint(scales * inv_ds), -32.0, 31.0)
    eff_sc = (q_sc * d_sup)[:, :, None]
    inv_eff = np.where(np.abs(eff_sc) > 0.0, 1.0 / eff_sc, 0.0)
    q = np.clip(np.rint(x * inv_eff), -4.0, 3.0)
    return (q * eff_sc).reshape(orig_shape)


def quant_dequant_np(arr: np.ndarray, fmt: str) -> np.ndarray:
    """Quantize and immediately dequantize a NumPy array using exact block geometry."""
    f = str(fmt).lower()
    if f in ("b", "bf16"):
        return np.asarray(arr, dtype=np.float32)
    if f in ("3", "q3_k"):
        return _quant_dequant_q3_k_np(arr)
    if f in ("4", "q4_k"):
        return _quant_dequant_kblock_asym_np(arr, bits=4)
    if f in ("5", "q5_k"):
        return _quant_dequant_kblock_asym_np(arr, bits=5)
    if f in ("6", "q6_k"):
        return _quant_dequant_q6_k_np(arr)
    if f in ("8", "q8_0"):
        return _quant_dequant_q8_0_np(arr)
    if f in ("iq4_nl",):
        return _quant_dequant_iq4nl_np(arr)
    raise ValueError(f"unsupported quant format: {fmt!r}")


def quant_dequant_torch(tensor, fmt: str):
    """Fast GPU/CPU PyTorch exact block quant/dequant preserving tensor dtype & device."""
    import torch

    f = str(fmt).lower()
    if f in ("b", "bf16"):
        return tensor
    orig_dtype = tensor.dtype
    orig_shape = tensor.shape
    if f in ("8", "q8_0"):
        x = tensor.float().reshape(-1, 32)
        d = (x.abs().amax(dim=1, keepdim=True) / 127.0).to(torch.float16).float()
        inv_d = torch.where(d > 0.0, 1.0 / d, torch.zeros_like(d))
        q = torch.clamp(torch.round(x * inv_d), -127.0, 127.0)
        return (q * d).reshape(orig_shape).to(orig_dtype)
    if f == "iq4_nl":
        x = tensor.float().reshape(-1, 32)
        cb = torch.from_numpy(KVALUES_IQ4NL).to(device=x.device, dtype=torch.float32)
        idx_max = x.abs().argmax(dim=1)
        max_val = x.gather(1, idx_max[:, None])
        d = (max_val / -127.0).to(torch.float16).float()
        inv_d = torch.where(d.abs() > 0.0, 1.0 / d, torch.zeros_like(d))
        scaled = x * inv_d
        code_idx = (scaled.unsqueeze(-1) - cb.view(1, 1, 16)).abs().argmin(dim=-1)
        return (cb[code_idx] * d).reshape(orig_shape).to(orig_dtype)
    if f in ("4", "q4_k", "5", "q5_k"):
        bits = 4 if f in ("4", "q4_k") else 5
        qmax = float((1 << bits) - 1)
        x = tensor.float().reshape(-1, 8, 32)
        mins = (-x.amin(dim=2)).clamp_min(0.0)
        scales = (x.amax(dim=2) + mins) / qmax
        d_sup = (scales.amax(dim=1, keepdim=True) / 63.0).to(torch.float16).float()
        dmin_sup = (mins.amax(dim=1, keepdim=True) / 63.0).to(torch.float16).float()
        inv_ds = torch.where(d_sup > 0.0, 1.0 / d_sup, torch.zeros_like(d_sup))
        inv_dm = torch.where(dmin_sup > 0.0, 1.0 / dmin_sup, torch.zeros_like(dmin_sup))
        eff_sc = (torch.clamp(torch.round(scales * inv_ds), 0.0, 63.0) * d_sup).unsqueeze(-1)
        eff_mn = (torch.clamp(torch.round(mins * inv_dm), 0.0, 63.0) * dmin_sup).unsqueeze(-1)
        inv_eff = torch.where(eff_sc > 0.0, 1.0 / eff_sc, torch.zeros_like(eff_sc))
        q = torch.clamp(torch.round((x + eff_mn) * inv_eff), 0.0, qmax)
        return (q * eff_sc - eff_mn).reshape(orig_shape).to(orig_dtype)
    if f in ("6", "q6_k"):
        x = tensor.float().reshape(-1, 16, 16)
        scales = x.abs().amax(dim=2) / 31.0
        d_sup = (scales.amax(dim=1, keepdim=True) / 127.0).to(torch.float16).float()
        inv_ds = torch.where(d_sup > 0.0, 1.0 / d_sup, torch.zeros_like(d_sup))
        eff_sc = (torch.clamp(torch.round(scales * inv_ds), -127.0, 127.0) * d_sup).unsqueeze(-1)
        inv_eff = torch.where(eff_sc.abs() > 0.0, 1.0 / eff_sc, torch.zeros_like(eff_sc))
        q = torch.clamp(torch.round(x * inv_eff), -32.0, 31.0)
        return (q * eff_sc).reshape(orig_shape).to(orig_dtype)
    if f in ("3", "q3_k"):
        x = tensor.float().reshape(-1, 16, 16)
        scales = x.abs().amax(dim=2) / 3.0
        d_sup = (scales.amax(dim=1, keepdim=True) / 31.0).to(torch.float16).float()
        inv_ds = torch.where(d_sup > 0.0, 1.0 / d_sup, torch.zeros_like(d_sup))
        eff_sc = (torch.clamp(torch.round(scales * inv_ds), -32.0, 31.0) * d_sup).unsqueeze(-1)
        inv_eff = torch.where(eff_sc.abs() > 0.0, 1.0 / eff_sc, torch.zeros_like(eff_sc))
        q = torch.clamp(torch.round(x * inv_eff), -4.0, 3.0)
        return (q * eff_sc).reshape(orig_shape).to(orig_dtype)
    raise ValueError(f"unsupported quant format: {fmt!r}")


# --------------------------------------------------------------------------------------
# Signed Normalized H128 Hadamard Rotation Helpers (FITQ fq6 Hypothesis Test)
# --------------------------------------------------------------------------------------
_H128_MAT_NP_CACHE: Optional[np.ndarray] = None
_H128_MAT_TORCH_CACHE: Dict[str, Any] = {}


def _h128_matrix_np() -> np.ndarray:
    global _H128_MAT_NP_CACHE
    if _H128_MAT_NP_CACHE is None:
        h = np.array([[1.0]], dtype=np.float64)
        for _ in range(7):
            h = np.block([[h, h], [h, -h]])
        _H128_MAT_NP_CACHE = (h / math.sqrt(128.0)).astype(np.float32)
    return _H128_MAT_NP_CACHE


def apply_h128_fwd_np(arr: np.ndarray) -> np.ndarray:
    """Apply signed normalized H128 along 128-wide blocks of the last axis: (x * sign) @ H128."""
    orig = arr.shape
    if orig[-1] % 128 != 0:
        raise ValueError(f"last dim {orig[-1]} must be divisible by 128 for H128")
    x = np.asarray(arr, dtype=np.float32).reshape(-1, 128)
    s = H128_SIGN_NP.astype(np.float32)
    return ((x * s[None, :]) @ _h128_matrix_np()).reshape(orig)


def apply_h128_inv_np(arr: np.ndarray) -> np.ndarray:
    """Exact inverse of apply_h128_fwd_np: (y @ H128) * sign."""
    orig = arr.shape
    if orig[-1] % 128 != 0:
        raise ValueError(f"last dim {orig[-1]} must be divisible by 128 for H128")
    y = np.asarray(arr, dtype=np.float32).reshape(-1, 128)
    s = H128_SIGN_NP.astype(np.float32)
    return ((y @ _h128_matrix_np()) * s[None, :]).reshape(orig)


def quant_dequant_h128_np(arr: np.ndarray, fmt: str) -> np.ndarray:
    """Quantize/dequantize in signed H128-rotated coordinates and invert back to native basis."""
    if str(fmt).lower() in ("b", "bf16"):
        return np.asarray(arr, dtype=np.float32)
    if arr.shape[-1] % 128 != 0:
        return quant_dequant_np(arr, fmt)
    return apply_h128_inv_np(quant_dequant_np(apply_h128_fwd_np(arr), fmt))


def _h128_consts_torch(device):
    import torch

    key = str(device)
    got = _H128_MAT_TORCH_CACHE.get(key)
    if got is None:
        h = torch.from_numpy(_h128_matrix_np()).to(device=device, dtype=torch.float32)
        s = torch.from_numpy(H128_SIGN_NP.astype(np.float32)).to(device=device, dtype=torch.float32)
        got = (h, s)
        _H128_MAT_TORCH_CACHE[key] = got
    return got


def quant_dequant_h128_torch(tensor, fmt: str):
    """Fast GPU/CPU signed H128 rotation -> block quant/dequant -> inverse H128."""
    f = str(fmt).lower()
    if f in ("b", "bf16") or tensor.shape[-1] % 128 != 0:
        return quant_dequant_torch(tensor, fmt)
    orig_dtype = tensor.dtype
    orig_shape = tensor.shape
    h, s = _h128_consts_torch(tensor.device)
    x = tensor.float().reshape(-1, 128)
    x_rot = (x * s[None, :]) @ h
    q_rot = quant_dequant_torch(x_rot, fmt)
    x_rec = (q_rot @ h) * s[None, :]
    return x_rec.reshape(orig_shape).to(orig_dtype)


# --------------------------------------------------------------------------------------
# Exact Online FP64 Full-Vocabulary KL Divergence (QuantMark SPEC.md sections 2-5)
# --------------------------------------------------------------------------------------
def fp64_kl_positions_np(
    teacher_logits: np.ndarray,
    student_logits: np.ndarray,
    *,
    chunk_rows: int = 256,
) -> Dict[str, Any]:
    """Exact online FP64 full-vocab forward KL: max(0, sum(exp(lp) * (lp - lq)))."""
    t = np.asarray(teacher_logits)
    s = np.asarray(student_logits)
    if t.ndim != 2 or s.shape != t.shape:
        raise ValueError(f"logit shape mismatch: teacher={t.shape} student={s.shape}")
    if t.shape[0] == 0 or t.shape[1] == 0:
        raise ValueError("empty logits array")
    n_rows = int(t.shape[0])
    step = max(1, int(chunk_rows))
    kls = np.empty((n_rows,), dtype=np.float64)
    argmax_match = 0
    for r0 in range(0, n_rows, step):
        r1 = min(n_rows, r0 + step)
        tc = np.asarray(t[r0:r1], dtype=np.float64)
        sc = np.asarray(s[r0:r1], dtype=np.float64)
        if not (np.all(np.isfinite(tc)) and np.all(np.isfinite(sc))):
            raise ValueError(f"non-finite logits in chunk [{r0}:{r1}]")
        tm = tc - tc.max(axis=-1, keepdims=True)
        lp = tm - np.log(np.exp(tm).sum(axis=-1, keepdims=True))
        sm = sc - sc.max(axis=-1, keepdims=True)
        lq = sm - np.log(np.exp(sm).sum(axis=-1, keepdims=True))
        d = (np.exp(lp) * (lp - lq)).sum(axis=-1)
        kls[r0:r1] = np.maximum(0.0, d)
        argmax_match += int(np.sum(np.argmax(tc, axis=-1) == np.argmax(sc, axis=-1)))
    return {
        "kl_per_pos": kls,
        "kl_sum": float(kls.sum()),
        "kl_mean": float(kls.mean()),
        "n_pos": n_rows,
        "argmax_matches": argmax_match,
        "argmax_rate": float(argmax_match / n_rows),
    }


def fp64_kl_positions_torch(
    teacher_logits,
    student_logits,
    *,
    chunk_rows: int = 256,
) -> Dict[str, Any]:
    """Exact GPU/CPU online FP64 full-vocab forward KL matching fp64_kl_positions_np."""
    import torch

    if teacher_logits.ndim != 2 or student_logits.shape != teacher_logits.shape:
        raise ValueError(f"logit shape mismatch: {tuple(teacher_logits.shape)} vs {tuple(student_logits.shape)}")
    n_rows = int(teacher_logits.shape[0])
    step = max(1, int(chunk_rows))
    kls = torch.empty((n_rows,), dtype=torch.float64, device="cpu")
    argmax_match = 0
    for r0 in range(0, n_rows, step):
        r1 = min(n_rows, r0 + step)
        tc = teacher_logits[r0:r1].to(dtype=torch.float64)
        sc = student_logits[r0:r1].to(dtype=torch.float64)
        if not (bool(torch.isfinite(tc).all().item()) and bool(torch.isfinite(sc).all().item())):
            raise ValueError(f"non-finite logits in chunk [{r0}:{r1}]")
        lp = torch.log_softmax(tc, dim=-1)
        lq = torch.log_softmax(sc, dim=-1)
        d = (lp.exp() * (lp - lq)).sum(dim=-1).clamp_min(0.0)
        kls[r0:r1] = d.cpu()
        argmax_match += int((tc.argmax(dim=-1) == sc.argmax(dim=-1)).sum().item())
    kl_np = kls.numpy()
    return {
        "kl_per_pos": kl_np,
        "kl_sum": float(kl_np.sum()),
        "kl_mean": float(kl_np.mean()),
        "n_pos": n_rows,
        "argmax_matches": argmax_match,
        "argmax_rate": float(argmax_match / n_rows),
    }


# --------------------------------------------------------------------------------------
# Exact C2 Circular 1024-State Trellis (k=1..8) + 1-Sweep Shrunk GSQ (check_ri559.py)
# --------------------------------------------------------------------------------------
def fwht_np(x: np.ndarray, n: int) -> np.ndarray:
    """Normalized Fast Walsh-Hadamard Transform along the last axis."""
    v = np.array(x, dtype=np.float64, copy=True, order="C")
    steps = int(math.log2(n))
    for i in range(steps):
        w = v.reshape(-1, 2, 1 << i)
        l, r = w[:, 0].copy(), w[:, 1].copy()
        w[:, 0], w[:, 1] = l + r, l - r
    return v / math.sqrt(float(n))


def c2_lut_np(k: int) -> np.ndarray:
    """Exact C2 window value lookup table for k in 1..8 (shape [2^(k+10), 2], float64)."""
    k_i = int(k)
    if k_i < 1 or k_i > 8:
        raise ValueError(f"unsupported k={k_i}; expected 1..8")
    v = np.arange(1 << (k_i + 10), dtype=np.uint32)
    with np.errstate(over="ignore"):
        x = (v * np.uint32(0x9E3779B1) + np.uint32(0x7F4A7C15)) << np.uint32(22 - k_i)
        z = ((x >> np.uint32(16)) | (x << np.uint32(16))) * np.uint32(0x2C1B3C6D) + np.uint32(0x9E3779B9)
        z2 = z * np.uint32(0x297A2D39) + np.uint32(0x7F4A7C15)
        h1 = (z & np.uint32(0x8FFF8FFF)) ^ np.uint32(0x3B603B60)
        h2 = (z2 & np.uint32(0x8FFF8FFF)) ^ np.uint32(0x3B603B60)
    p1 = h1.astype("<u4").view("<f2").reshape(-1, 2)
    p2 = h2.astype("<u4").view("<f2").reshape(-1, 2)
    return (p1.astype(np.float32) + p2.astype(np.float32)).astype(np.float16).astype(np.float64)


def c2_viterbi_closed_np(
    y: np.ndarray,
    k: int,
    tab: np.ndarray,
    *,
    factor: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two-pass 1024-state circular C2 Viterbi encoder (check_ri559.py:86-131)."""
    k_i = int(k)
    nk = 1 << k_i
    arr = np.asarray(y, dtype=np.float64)
    n_blk = arr.shape[0]
    rms = math.sqrt(float(np.mean(tab * tab)))
    scale = np.maximum(
        np.asarray(np.sqrt((arr * arr).mean(axis=1)) / rms * factor, dtype=np.float16).astype(np.float64),
        2.0 ** -24,
    )
    q = (arr / scale[:, None]).reshape(n_blk, 64, 2).astype(np.float32)
    tf = tab.astype(np.float32)
    base = (tf * tf).sum(axis=1)
    ii = np.arange(n_blk)
    cost = np.zeros((n_blk, 1024), dtype=np.float32)
    edges = np.empty((64, n_blk, 1024), dtype=np.uint8)
    root = np.zeros((n_blk,), dtype=np.int64)
    for phase in range(2):
        if phase == 1:
            root = cost.argmin(axis=1)
            cost.fill(np.inf)
            cost[ii, root] = 0.0
        for j in range(64):
            branch = (-2.0 * q[:, j]) @ tf.T
            branch += base
            branch.reshape(n_blk, nk, 1024)[:] += cost[:, None, :]
            states = branch.reshape(n_blk, 1024, nk)
            if phase == 1:
                pred = states.argmin(axis=2)
                edges[j] = pred.astype(np.uint8)
                cost = np.take_along_axis(states, pred[:, :, None], axis=2)[:, :, 0]
            else:
                cost = states.min(axis=2)
    v = root.copy()
    stream = np.empty((n_blk, 64), dtype=np.uint8)
    for j in range(63, -1, -1):
        lo = edges[j, ii, v].astype(np.int64)
        stream[:, j] = lo.astype(np.uint8)
        v = ((v << k_i) & 1023) | lo
    if not np.all(v == root):
        raise ValueError(f"C2 circular closure failed for k={k_i}")
    raw = np.packbits(((stream[..., None] >> np.arange(k_i)) & 1).reshape(n_blk, -1), axis=1, bitorder="little")
    words = raw.copy().view("<u4")
    pos = np.arange(64) * k_i
    off = pos // 32
    shift = (pos % 32).astype(np.uint64)
    if k_i == 8:
        n_words = 16
    else:
        n_words = 2 * k_i
    z = (words[:, off].astype(np.uint64) >> shift) | (words[:, (off + 1) % n_words].astype(np.uint64) << (32 - shift))
    win = (z & np.uint64((1 << (k_i + 10)) - 1)).astype(np.int32)
    decoded = tab[win].reshape(n_blk, 128) * scale[:, None]
    return decoded, scale, win


def c2_gsq_sweep_np(
    y: np.ndarray,
    win: np.ndarray,
    tab: np.ndarray,
    k: int,
    init_scale: np.ndarray,
) -> np.ndarray:
    """One greedy coordinate sweep with half-shrunk LS scale update (check_ri559.py:232-254)."""
    k_i = int(k)
    v = win.astype(np.int32).copy()
    target = (y / init_scale[:, None]).reshape(len(y), 64, 2)
    rr = np.arange(len(y))
    offsets = np.arange(1 + math.ceil(10.0 / k_i))
    deltas = np.r_[0, 1 << np.arange(k_i)]
    toggle = (deltas[:, None] << (k_i * offsets)) & ((1 << (10 + k_i)) - 1)
    for j in range(64):
        p = (j - offsets) % 64
        candidates = v[:, None, p] ^ toggle
        loss = np.square(tab[candidates] - target[:, None, p]).sum(axis=(2, 3))
        v[:, p] = candidates[rr, loss.argmin(axis=1)]
    if not np.all((v >> k_i) == (np.roll(v, -1, axis=1) & 1023)):
        raise ValueError(f"C2 GSQ broke circular link invariant for k={k_i}")
    w = tab[v].reshape(-1, 128)
    est = (y * w).sum(axis=1) / np.maximum((w * w).sum(axis=1), 1e-12)
    scale = np.asarray(0.5 * (init_scale + est), dtype=np.float16).astype(np.float64)
    cand_b = w * scale[:, None]
    orig_a = tab[win].reshape(-1, 128) * init_scale[:, None]
    sse_a = np.square(orig_a - y).sum(axis=1)
    sse_b = np.square(cand_b - y).sum(axis=1)
    return np.where((sse_b < sse_a)[:, None], cand_b, orig_a)


def solve_balanced_replica_dp(
    cost_matrix: np.ndarray,
    lo_k: int,
    hi_k: int,
    total_units: int,
) -> Tuple[float, Tuple[int, ...]]:
    """Exact deterministic DP assigning integer widths in [lo_k, hi_k] summing to total_units."""
    dp_map: Dict[int, Tuple[float, Tuple[int, ...]]] = {0: (0.0, ())}
    for row in cost_matrix:
        nxt: Dict[int, Tuple[float, Tuple[int, ...]]] = {}
        for s_used, (price, path) in dp_map.items():
            for k in range(int(lo_k), int(hi_k) + 1):
                ns = s_used + k
                if ns > total_units:
                    continue
                cand = (price + float(row[k - 1]), path + (k,))
                if ns not in nxt or cand < nxt[ns]:
                    nxt[ns] = cand
        dp_map = nxt
    if total_units not in dp_map:
        raise ValueError(f"unfillable DP cap total_units={total_units} for [{lo_k}, {hi_k}]")
    return dp_map[total_units]
