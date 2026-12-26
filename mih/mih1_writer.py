#!/usr/bin/env python3
"""mih1_writer.py - Exact canonical MIH1 v1 container writer & structural validator.

Matches haro-v095-dev-src/include/haro/artifact/mih_reader.hpp & src/artifact/mih_reader.cpp
byte-for-byte, verified against qwen4_mih42_kv6_ldlq_24gb_bf16.mih (12,582,915,072 B, flags=11, kv=6).
Zero weight hashing.
"""
from __future__ import annotations

import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

MIH_MAGIC = b"MIH1"
MIH_FORMAT_VERSION = 1
MIH_HEADER_BYTES = 512
MIH_ALIGN_BYTES = 64
MIH_BLOCK_SIZE = 128
MIH_RES_GROUP_SIZE = 64
MIH_ROLES = 3
MIH_MAX_FINITE_SCALE_F16 = 0x7BFF

FLAG_ROTATED = 1 << 0
FLAG_SCALE_CLAMP_7BFF = 1 << 1
FLAG_SOURCE_GGUF_SMOKE = 1 << 2
FLAG_RES_FROM_BF16_TQT = 1 << 3
DEFAULT_MIH42_FLAGS = FLAG_ROTATED | FLAG_SCALE_CLAMP_7BFF | FLAG_RES_FROM_BF16_TQT  # 11

RES1_CENTROIDS_F32: Tuple[float, ...] = (-1.0, 1.0)
LM2_CENTROIDS_F32: Tuple[float, ...] = (-1.5104176, -0.45278, 0.45278, 1.5104176)
LM3_CENTROIDS_F32: Tuple[float, ...] = (
    -2.1519457, -1.3439093, -0.7560052, -0.2450942,
     0.2450942,  0.7560052,  1.3439093,  2.1519457,
)

HEADER_FMT = "<4s15I24Q4f8f2f4H8H12I12I64s16s"
LAYER_FMT = "<2I6Q2f"
assert struct.calcsize(HEADER_FMT) == MIH_HEADER_BYTES
assert struct.calcsize(LAYER_FMT) == 64


def align64(v: int) -> int:
    return (int(v) + (MIH_ALIGN_BYTES - 1)) & ~(MIH_ALIGN_BYTES - 1)


def _f32_to_f16_u16(val: float) -> int:
    return int(np.float16(val).view(np.uint16))


@dataclass
class Mih1Geom:
    kv: int
    d_model: int
    d_ff: int
    role_rows: Tuple[int, int, int]
    role_cols: Tuple[int, int, int]
    role_tqt_blocks: Tuple[int, int, int]
    role_tqt_codes_bytes: Tuple[int, int, int]
    role_tqt_scales_bytes: Tuple[int, int, int]
    base_role_codes_off: Tuple[int, int, int]
    base_role_scales_off: Tuple[int, int, int]
    base_expert_bytes: int
    res_role_codes_off: List[List[int]]
    res_role_scales_off: List[List[int]]
    res_expert_bytes: Tuple[int, int, int, int]


def compute_mih1_geom(kv: int = 6, d_model: int = 2048, d_ff: int = 512) -> Mih1Geom:
    if kv not in (4, 5, 6, 8):
        raise ValueError(f"MIH1 unsupported kv={kv}")
    if d_model <= 0 or d_ff <= 0 or d_model % 128 != 0 or d_ff % 128 != 0:
        raise ValueError(f"MIH1 d_model={d_model}, d_ff={d_ff} must be positive multiples of 128")
    # Role order: 0=gate_proj [d_ff, d_model], 1=up_proj [d_ff, d_model], 2=down_proj [d_model, d_ff]
    role_rows = (d_ff, d_ff, d_model)
    role_cols = (d_model, d_model, d_ff)
    tqt_blocks: List[int] = []
    codes_b: List[int] = []
    scales_b: List[int] = []
    c_off: List[int] = []
    s_off: List[int] = []
    off = 0
    for r in range(3):
        elems = role_rows[r] * role_cols[r]
        nb = elems // MIH_BLOCK_SIZE
        cb = nb * 8 * kv
        sb = nb * 2
        tqt_blocks.append(nb)
        codes_b.append(cb)
        scales_b.append(sb)
        c_off.append(off)
        off = align64(off + cb)
        s_off.append(off)
        off = align64(off + sb)
    base_exp_b = align64(off)

    # Exact derived residual plane metadata (matches mih_reader.cpp even when res_plane_mask == 0)
    res_c_off = [[0, 0, 0] for _ in range(4)]
    res_s_off = [[0, 0, 0] for _ in range(4)]
    res_exp_b = [0, 0, 0, 0]
    for tier in (1, 2, 3):
        roff = 0
        for r in range(3):
            elems = role_rows[r] * role_cols[r]
            rcb = (elems // 8) * tier
            rsb = (elems // MIH_RES_GROUP_SIZE) * 2
            res_c_off[tier][r] = roff
            roff = align64(roff + rcb)
            res_s_off[tier][r] = roff
            roff = align64(roff + rsb)
        res_exp_b[tier] = align64(roff)

    return Mih1Geom(
        kv=kv,
        d_model=d_model,
        d_ff=d_ff,
        role_rows=role_rows,
        role_cols=role_cols,
        role_tqt_blocks=(tqt_blocks[0], tqt_blocks[1], tqt_blocks[2]),
        role_tqt_codes_bytes=(codes_b[0], codes_b[1], codes_b[2]),
        role_tqt_scales_bytes=(scales_b[0], scales_b[1], scales_b[2]),
        base_role_codes_off=(c_off[0], c_off[1], c_off[2]),
        base_role_scales_off=(s_off[0], s_off[1], s_off[2]),
        base_expert_bytes=base_exp_b,
        res_role_codes_off=res_c_off,
        res_role_scales_off=res_s_off,
        res_expert_bytes=(res_exp_b[0], res_exp_b[1], res_exp_b[2], res_exp_b[3]),
    )


def build_mih1_header_v1(
    *,
    n_layers: int = 40,
    n_experts: int = 256,
    d_model: int = 2048,
    d_ff: int = 512,
    kv: int = 6,
    flags: int = DEFAULT_MIH42_FLAGS,
    source_tag: str = "bf16:mih1_v1",
) -> Tuple[bytes, Mih1Geom, int, int, int]:
    geom = compute_mih1_geom(kv=kv, d_model=d_model, d_ff=d_ff)
    dir_off = MIH_HEADER_BYTES
    dir_bytes = n_layers * 64
    base_slab_off = align64(dir_off + dir_bytes)
    layer_base_bytes = n_experts * geom.base_expert_bytes
    base_slab_bytes = n_layers * layer_base_bytes
    total_file_bytes = base_slab_off + base_slab_bytes

    tag_b = source_tag.encode("ascii", errors="replace")[:63].ljust(64, b"\x00")
    lm2_f16 = tuple(_f32_to_f16_u16(x) for x in LM2_CENTROIDS_F32)
    lm3_f16 = tuple(_f32_to_f16_u16(x) for x in LM3_CENTROIDS_F32)
    rc_flat = tuple(geom.res_role_codes_off[t][r] for t in range(4) for r in range(3))
    rs_flat = tuple(geom.res_role_scales_off[t][r] for t in range(4) for r in range(3))

    hdr = struct.pack(
        HEADER_FMT,
        MIH_MAGIC, MIH_FORMAT_VERSION, MIH_HEADER_BYTES, int(flags), int(kv), 0, 0, 0,
        int(n_layers), int(n_experts), int(d_model), int(d_ff), MIH_BLOCK_SIZE, MIH_RES_GROUP_SIZE, MIH_ROLES, 0,
        total_file_bytes, dir_off, dir_bytes, base_slab_off, base_slab_bytes, geom.base_expert_bytes,
        *geom.base_role_codes_off,
        *geom.base_role_scales_off,
        0, 0, 0, 0,
        0, 0, 0, 0,
        *geom.res_expert_bytes,
        *LM2_CENTROIDS_F32,
        *LM3_CENTROIDS_F32,
        *RES1_CENTROIDS_F32,
        *lm2_f16,
        *lm3_f16,
        *rc_flat,
        *rs_flat,
        tag_b,
        b"\x00" * 16,
    )
    assert len(hdr) == MIH_HEADER_BYTES
    return hdr, geom, base_slab_off, layer_base_bytes, total_file_bytes


def pack_layer_entry(layer_idx: int, n_experts: int, base_off: int, base_bytes: int, tqt_sqnr_db: float = 0.0, res_sqnr_db: float = 0.0) -> bytes:
    return struct.pack(LAYER_FMT, int(layer_idx), int(n_experts), int(base_off), int(base_bytes), 0, 0, 0, 0, float(tqt_sqnr_db), float(res_sqnr_db))


def check_scales_f16_finite_clamped(scales_u16: np.ndarray) -> Tuple[int, int]:
    """Return (checked_count, bad_count) for finite & <= 0x7BFF FP16 scale checks."""
    arr = np.asarray(scales_u16, dtype="<u2").reshape(-1)
    bad = int(np.count_nonzero((arr & np.uint16(0x7FFF)) > np.uint16(MIH_MAX_FINITE_SCALE_F16)))
    return int(arr.size), bad


def select_best_row_on_panel_np(
    w_ref_row: np.ndarray,
    candidates: Sequence[np.ndarray],
    h_panel: np.ndarray,
) -> Tuple[int, List[float]]:
    """E3 document-disjoint tune_panel whole-row selector: argmin_i (w - q_i)^T H_panel (w - q_i)."""
    w = np.asarray(w_ref_row, dtype=np.float64).reshape(-1)
    hp = np.asarray(h_panel, dtype=np.float64)
    scores: List[float] = []
    best_i = 0
    best_s = float("inf")
    for idx, q in enumerate(candidates):
        d = w - np.asarray(q, dtype=np.float64).reshape(-1)
        s = float(d @ (hp @ d))
        if not math.isfinite(s):
            s = float("inf")
        scores.append(s)
        if s < best_s:
            best_s = s
            best_i = idx
    return best_i, scores


def write_mih1_file(
    out_path: Path,
    *,
    n_layers: int,
    n_experts: int,
    d_model: int,
    d_ff: int,
    kv: int,
    source_tag: str,
    layer_provider: Callable[[int, Mih1Geom], Tuple[bytes, float]],
    flags: int = DEFAULT_MIH42_FLAGS,
) -> Dict[str, Any]:
    """Stream-write a complete MIH1 v1 file (layer_provider returns (layer_bytes, sqnr_db))."""
    hdr, geom, base_slab_off, layer_base_bytes, total_bytes = build_mih1_header_v1(
        n_layers=n_layers, n_experts=n_experts, d_model=d_model, d_ff=d_ff,
        kv=kv, flags=flags, source_tag=source_tag,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    dir_entries: List[bytes] = []
    sqnrs: List[float] = []
    with tmp_path.open("wb") as fo:
        fo.write(hdr)
        fo.write(b"\x00" * (n_layers * 64))
        assert fo.tell() == base_slab_off
        for li in range(n_layers):
            l_off = base_slab_off + li * layer_base_bytes
            l_bytes, sqnr_db = layer_provider(li, geom)
            if len(l_bytes) != layer_base_bytes:
                raise RuntimeError(f"MIH1 layer {li} size {len(l_bytes)} != {layer_base_bytes}")
            fo.write(l_bytes)
            dir_entries.append(pack_layer_entry(li, n_experts, l_off, layer_base_bytes, tqt_sqnr_db=sqnr_db))
            sqnrs.append(float(sqnr_db))
        fo.seek(MIH_HEADER_BYTES)
        for de in dir_entries:
            fo.write(de)
    os.replace(tmp_path, out_path)
    actual_sz = out_path.stat().st_size
    if actual_sz != total_bytes:
        raise RuntimeError(f"MIH1 file size {actual_sz} != expected {total_bytes}")
    return {
        "path": str(out_path),
        "bytes": actual_sz,
        "kv": kv,
        "flags": flags,
        "n_layers": n_layers,
        "n_experts": n_experts,
        "mean_tqt_sqnr_db": round(sum(sqnrs) / max(1, len(sqnrs)), 3),
    }


def validate_mih1_file(path: Path, verify_all_scales: bool = True) -> Dict[str, Any]:
    """Structural & FP16 scale validation matching MihReader::open (zero weight hashing!)."""
    fsize = path.stat().st_size
    if fsize < MIH_HEADER_BYTES:
        raise RuntimeError(f"MIH1 too small: {fsize}")
    with path.open("rb") as f:
        hdr = f.read(MIH_HEADER_BYTES)
        vals = struct.unpack(HEADER_FMT, hdr)
        magic, ver, hdr_b, flags, kv, code_kind, res_tier, res_mask = vals[:8]
        n_layers, n_experts, d_model, d_ff, blk, res_grp, n_roles, rsv0 = vals[8:16]
        total_b, dir_off, dir_b, base_off, base_b, base_exp_b = vals[16:22]
        if magic != MIH_MAGIC or ver != MIH_FORMAT_VERSION or hdr_b != MIH_HEADER_BYTES:
            raise RuntimeError(f"Bad MIH1 header: magic={magic} ver={ver} hdr_b={hdr_b}")
        if total_b != fsize:
            raise RuntimeError(f"MIH1 size mismatch: hdr={total_b} actual={fsize}")
        geom = compute_mih1_geom(kv=kv, d_model=d_model, d_ff=d_ff)
        if base_exp_b != geom.base_expert_bytes:
            raise RuntimeError(f"MIH1 base_expert_bytes mismatch: {base_exp_b} != {geom.base_expert_bytes}")
        if base_off % MIH_ALIGN_BYTES != 0 or dir_off != MIH_HEADER_BYTES or dir_b != n_layers * 64:
            raise RuntimeError("MIH1 directory/slab alignment mismatch")
        f.seek(dir_off)
        dir_raw = f.read(dir_b)
        checked = 0
        bad = 0
        for li in range(n_layers):
            e = struct.unpack(LAYER_FMT, dir_raw[li * 64 : (li + 1) * 64])
            if e[0] != li or e[1] != n_experts or e[2] != base_off + li * n_experts * base_exp_b:
                raise RuntimeError(f"MIH1 layer entry {li} invalid: {e}")
            if verify_all_scales:
                for ei in range(n_experts):
                    e_base = e[2] + ei * base_exp_b
                    for r in range(3):
                        f.seek(e_base + geom.base_role_scales_off[r])
                        sb = f.read(geom.role_tqt_scales_bytes[r])
                        c, b = check_scales_f16_finite_clamped(np.frombuffer(sb, dtype="<u2"))
                        checked += c
                        bad += b
        if bad != 0:
            raise RuntimeError(f"MIH1 found {bad} nonfinite/unclamped FP16 scales")
    return {
        "valid": True,
        "bytes": fsize,
        "magic": magic.decode("ascii"),
        "version": ver,
        "flags": flags,
        "kv": kv,
        "n_layers": n_layers,
        "n_experts": n_experts,
        "d_model": d_model,
        "d_ff": d_ff,
        "scales_checked": checked,
        "nonfinite": bad,
    }
