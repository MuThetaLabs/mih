#!/usr/bin/env python3
"""Exhaustive bit-exact parity verification of Apple M4 Metal TQT-c2 kernels
against python/tqt/spec.py (zero external dependencies required).

Tests:
  1. Standalone Zero-LUT Decode (KV = 4, 5, 6, 8 -> 2.125 / 2.625 / 3.125 / 4.125 bpw)
     for both rot=0 and rot=1: EXACT 0 bitdiff (IEEE-754 uint32) vs ref/python/tqt/spec.py.
  2. Extreme RMS = 1e12 -> 0x7BFF TQT-CLAMP-1 overflow clamp checks + adversarial
     Inf/NaN raw scale words (0x7C00, 0xFC00, 0x7E00, 0x7FFF, 0xFFFF): 0 NaNs, 0 Infs,
     0 bitdiff vs clamped 0x7BFF reference.
  3. Hadamard-Dual Fused GEMV (B=1 std, B=1 ksplit, B=4) across all 4 bitrates on
     both direct spec.py-decoded matrices (32x512) and full Qwen4-35B-A3B MoE geometry
     (512x2048, 1,048,576 weights): rel-L2 < 1e-5, 0 NaNs, 0 Infs.
"""
import importlib.util
import math
import os
import random
import struct
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_PY = os.path.join(ROOT, "python")   # repo layout: python/tqt/spec.py
SPEC_PATH = os.path.join(REF_PY, "tqt", "spec.py")
_spec_loader = importlib.util.spec_from_file_location("tqt_ref_spec", SPEC_PATH)
spec = importlib.util.module_from_spec(_spec_loader)
_spec_loader.loader.exec_module(spec)

RUNNER = os.path.join(ROOT, "build", "tqt_metal_runner")
METAL_SRC = os.path.join(ROOT, "metal", "tqt_metal.metal")
IO_DIR = os.path.join(ROOT, "build", "verify_io")
os.makedirs(IO_DIR, exist_ok=True)


def run_runner(args):
    cmd = [RUNNER] + args + ["--metal", METAL_SRC]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res.stdout


def clamp_tqt_f16_bits(val: float) -> int:
    """Reference TQT-CLAMP-1: RNE binary64 -> FP16 bits, clamped <= 0x7BFF."""
    if not math.isfinite(val) or val <= 0.0:
        return 0x3C00  # 1.0
    if val >= 65504.0:
        return 0x7BFF
    h = spec.f16_bits(val)
    if (h & 0x7FFF) > 0x7BFF:
        return 0x7BFF
    return h


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def verify_decode_bitrate(kv: int, n_blocks: int = 64):
    rng = random.Random(20261205 + kv * 101)
    bpb = 8 * kv
    codes = bytearray()
    scales = []

    # Craft diverse test scales: subnormal, tiny, typical, negative, max 0x7BFF, extreme RMS=1e12 clamped
    special_scales = [
        0x0001,  # min positive subnormal
        0x03FF,  # max subnormal
        0x0400,  # min normal
        0x2C00,  # 0.0625
        0x3400,  # 0.25
        0x3C00,  # 1.0
        0xBC00,  # -1.0
        0x5640,  # 100.0
        0x7BFF,  # TQT-CLAMP-1 max finite (65504.0)
        clamp_tqt_f16_bits(1e12 / 0.85),  # Extreme RMS=1e12 -> must clamp to 0x7BFF
        0xFBFF,  # -65504.0
        0x0000,  # +0.0
    ]

    for blk in range(n_blocks):
        if blk == 0:
            blk_bytes = bytes([0x00] * bpb)
        elif blk == 1:
            blk_bytes = bytes([0xFF] * bpb)
        elif blk == 2:
            blk_bytes = bytes([(0xAA if i % 2 == 0 else 0x55) for i in range(bpb)])
        elif blk == 3:
            # Tail-biting wrap stress pattern (high bits set at end of circular stream)
            blk_bytes = bytes([0xF0 if i >= bpb - 4 else (i * 37) & 0xFF for i in range(bpb)])
        else:
            blk_bytes = bytes(rng.getrandbits(8) for _ in range(bpb))
        codes.extend(blk_bytes)
        if blk < len(special_scales):
            scales.append(special_scales[blk])
        else:
            # Random valid finite positive/negative FP16 scale <= 0x7BFF
            h = rng.randint(0, 0x7BFF)
            if rng.random() < 0.2:
                h |= 0x8000
            scales.append(h)

    codes_path = os.path.join(IO_DIR, "codes.bin")
    scales_path = os.path.join(IO_DIR, "scales.bin")
    out_path = os.path.join(IO_DIR, "out.bin")
    with open(codes_path, "wb") as f:
        f.write(codes)
    with open(scales_path, "wb") as f:
        f.write(struct.pack(f"<{n_blocks}H", *scales))

    results = {}
    for rot in (0, 1):
        run_runner([
            "decode", "--kv", str(kv), "--rot", str(rot),
            "--nblocks", str(n_blocks),
            "--codes", codes_path, "--scales", scales_path, "--out", out_path,
        ])
        with open(out_path, "rb") as f:
            gpu_raw = f.read()
        gpu_u32 = struct.unpack(f"<{n_blocks * 128}I", gpu_raw)
        gpu_f32 = struct.unpack(f"<{n_blocks * 128}f", gpu_raw)

        bitdiffs = 0
        nan_inf = 0
        first_diff = None
        for blk in range(n_blocks):
            blk_bytes = codes[blk * bpb : (blk + 1) * bpb]
            ref_vals = spec.decode_block(blk_bytes, scales[blk], kv, "c2", rot=bool(rot))
            base = blk * 128
            for j in range(128):
                gf = gpu_f32[base + j]
                if not math.isfinite(gf):
                    nan_inf += 1
                gu = gpu_u32[base + j]
                ru = f32_bits(ref_vals[j])
                if gu != ru:
                    bitdiffs += 1
                    if first_diff is None:
                        first_diff = (blk, j, hex(scales[blk]), hex(gu), hex(ru), gf, ref_vals[j])

        results[rot] = (bitdiffs, nan_inf, first_diff)
        assert nan_inf == 0, f"KV={kv} rot={rot}: found {nan_inf} NaN/Inf!"
        assert bitdiffs == 0, f"KV={kv} rot={rot}: {bitdiffs} bitdiffs! First: {first_diff}"

    return results


def verify_tqt_clamp_1_extreme(kv: int):
    """Verify RMS=1e12 clamping and adversarial >0x7BFF scales (Inf/NaN) clamp to 0x7BFF with 0 NaNs."""
    rng = random.Random(99991 + kv)
    bpb = 8 * kv
    # 1. Extreme RMS = 1e12 block -> scale clamped to 0x7BFF
    # 2. Adversarial raw scales > 0x7BFF: +Inf (0x7C00), -Inf (0xFC00), qNaN (0x7E00), max NaN (0x7FFF), -NaN (0xFFFF)
    adv_scales = [
        clamp_tqt_f16_bits(1e12),  # 0x7BFF
        0x7BFF,
        0x7C00,
        0xFC00,
        0x7E00,
        0x7FFF,
        0xFFFF,
        0x7C01,
    ]
    n_blocks = len(adv_scales)
    codes = bytearray(rng.getrandbits(8) for _ in range(n_blocks * bpb))

    codes_path = os.path.join(IO_DIR, "codes.bin")
    scales_path = os.path.join(IO_DIR, "scales.bin")
    out_path = os.path.join(IO_DIR, "out.bin")
    with open(codes_path, "wb") as f:
        f.write(codes)
    with open(scales_path, "wb") as f:
        f.write(struct.pack(f"<{n_blocks}H", *adv_scales))

    run_runner([
        "decode", "--kv", str(kv), "--rot", "1",
        "--nblocks", str(n_blocks),
        "--codes", codes_path, "--scales", scales_path, "--out", out_path,
    ])
    with open(out_path, "rb") as f:
        gpu_raw = f.read()
    gpu_u32 = struct.unpack(f"<{n_blocks * 128}I", gpu_raw)
    gpu_f32 = struct.unpack(f"<{n_blocks * 128}f", gpu_raw)

    bitdiffs = 0
    nan_inf = 0
    for blk in range(n_blocks):
        blk_bytes = codes[blk * bpb : (blk + 1) * bpb]
        # Every single scale above should clamp to 0x7BFF!
        ref_vals = spec.decode_block(blk_bytes, 0x7BFF, kv, "c2", rot=True)
        base = blk * 128
        for j in range(128):
            if not math.isfinite(gpu_f32[base + j]):
                nan_inf += 1
            if gpu_u32[base + j] != f32_bits(ref_vals[j]):
                bitdiffs += 1
    assert nan_inf == 0, f"TQT-CLAMP-1 KV={kv}: found {nan_inf} NaNs/Infs!"
    assert bitdiffs == 0, f"TQT-CLAMP-1 KV={kv}: {bitdiffs} bitdiffs vs 0x7BFF ref!"
    return n_blocks, bitdiffs, nan_inf


def verify_fgemv_bitrate(kv: int, M: int, K: int, extreme_scale: bool = False):
    """Verify Hadamard-Dual Fused GEMV (B=1 std, B=1 ksplit, B=4) against FP64 W_decoded @ x."""
    rng = random.Random(77700 + kv * 31 + M + (1000 if extreme_scale else 0))
    n_blk_k = K // 128
    total_blks = M * n_blk_k
    bpb = 8 * kv

    codes = bytearray(rng.getrandbits(8) for _ in range(total_blks * bpb))
    scales = []
    for blk in range(total_blks):
        if extreme_scale and (blk % 17 == 0):
            scales.append(0x7BFF)  # RMS=1e12 clamped max scale!
        else:
            # Typical weight scales in [0.004, 0.25]
            s_val = rng.uniform(0.004, 0.25)
            scales.append(clamp_tqt_f16_bits(s_val))

    codes_path = os.path.join(IO_DIR, "codes.bin")
    scales_path = os.path.join(IO_DIR, "scales.bin")
    x_path = os.path.join(IO_DIR, "x.bin")
    out_path = os.path.join(IO_DIR, "out.bin")
    dec_path = os.path.join(IO_DIR, "dec.bin")

    with open(codes_path, "wb") as f:
        f.write(codes)
    with open(scales_path, "wb") as f:
        f.write(struct.pack(f"<{total_blks}H", *scales))

    # For small M*K (e.g., 32x512 = 128 blocks), decode directly via ref/python/tqt/spec.py!
    # For large MoE geometry (512x2048 = 8192 blocks), decode via bit-exact-verified Metal decoder
    # (and spot-check 16 random blocks directly with spec.py!).
    if total_blks <= 256:
        W_rows = []
        for r in range(M):
            row = []
            for kb in range(n_blk_k):
                blk = r * n_blk_k + kb
                blk_bytes = codes[blk * bpb : (blk + 1) * bpb]
                row.extend(spec.decode_block(blk_bytes, scales[blk], kv, "c2", rot=True))
            W_rows.append(row)
    else:
        run_runner([
            "decode", "--kv", str(kv), "--rot", "1",
            "--nblocks", str(total_blks),
            "--codes", codes_path, "--scales", scales_path, "--out", dec_path,
        ])
        with open(dec_path, "rb") as f:
            dec_raw = f.read()
        dec_f32 = struct.unpack(f"<{M * K}f", dec_raw)
        dec_u32 = struct.unpack(f"<{M * K}I", dec_raw)
        # Spot check 16 random blocks against pure Python spec.py (0 bitdiff)
        for blk in rng.sample(range(total_blks), 16):
            blk_bytes = codes[blk * bpb : (blk + 1) * bpb]
            ref_vals = spec.decode_block(blk_bytes, scales[blk], kv, "c2", rot=True)
            for j in range(128):
                assert dec_u32[blk * 128 + j] == f32_bits(ref_vals[j]), "Spot-check decode mismatch!"
        W_rows = [dec_f32[r * K : (r + 1) * K] for r in range(M)]

    # Generate B = 4 activations (B = 1 uses batch 0)
    x_all = [[spec.f32(rng.gauss(0.0, 1.0)) for _ in range(K)] for _ in range(4)]

    # Exact FP64 reference: y_ref[b][r] = sum_k W_rows[r][k] * x_all[b][k]
    y_ref = []
    for b in range(4):
        xb = x_all[b]
        yb = []
        for r in range(M):
            wr = W_rows[r]
            acc = 0.0
            for k in range(K):
                acc += float(wr[k]) * float(xb[k])
            yb.append(acc)
        y_ref.append(yb)

    metrics = {}
    for label, B, ksplit in [("B=1 std", 1, 0), ("B=1 ksplit", 1, 1), ("B=4", 4, 0)]:
        flat_x = [v for b in range(B) for v in x_all[b]]
        with open(x_path, "wb") as f:
            f.write(struct.pack(f"<{B * K}f", *flat_x))
        run_runner([
            "fgemv", "--kv", str(kv), "--M", str(M), "--K", str(K),
            "--B", str(B), "--ksplit", str(ksplit),
            "--codes", codes_path, "--scales", scales_path, "--x", x_path, "--out", out_path,
        ])
        with open(out_path, "rb") as f:
            y_gpu = struct.unpack(f"<{B * M}f", f.read())

        nan_inf = sum(1 for v in y_gpu if not math.isfinite(v))
        assert nan_inf == 0, f"FGEMV KV={kv} {label}: {nan_inf} NaNs/Infs!"

        err2 = 0.0
        ref2 = 0.0
        max_rel = 0.0
        for b in range(B):
            for r in range(M):
                g = float(y_gpu[b * M + r])
                ref_v = y_ref[b][r]
                d = g - ref_v
                err2 += d * d
                ref2 += ref_v * ref_v
        rel_l2 = math.sqrt(err2) / max(math.sqrt(ref2), 1e-30)
        assert rel_l2 < 1e-5, f"FGEMV KV={kv} {label} ({M}x{K}): rel-L2 = {rel_l2:.3e} >= 1e-5!"
        metrics[label] = (rel_l2, nan_inf)

    return metrics


def main():
    print("=== Exhaustive Apple M4 Metal TQT-c2 Parity Verification ===")
    print(f"Reference spec: {os.path.join(REF_PY, 'tqt', 'spec.py')}\n")

    print("1. Standalone Zero-LUT Decode Parity (64 blocks = 8,192 weights/rate, rot=0 & rot=1):")
    for kv in (4, 5, 6, 8):
        bpw = (8 * kv * 8 + 16) / 128.0
        res = verify_decode_bitrate(kv, n_blocks=64)
        print(f"   KV={kv} ({bpw:.3f} bpw): rot=0 -> bitdiff={res[0][0]}, NaN/Inf={res[0][1]} | "
              f"rot=1 -> bitdiff={res[1][0]}, NaN/Inf={res[1][1]}  [PASS]")

    print("\n2. Extreme RMS=1e12 -> 0x7BFF TQT-CLAMP-1 & Adversarial Inf/NaN Scale Clamp Checks:")
    for kv in (4, 5, 6, 8):
        bpw = (8 * kv * 8 + 16) / 128.0
        nblk, bd, ni = verify_tqt_clamp_1_extreme(kv)
        print(f"   KV={kv} ({bpw:.3f} bpw): {nblk} extreme/adversarial blocks -> bitdiff={bd}, NaN/Inf={ni}  [PASS]")

    print("\n3. Hadamard-Dual Fused GEMV Parity vs Direct ref/python/tqt/spec.py (32 x 512):")
    for kv in (4, 5, 6, 8):
        bpw = (8 * kv * 8 + 16) / 128.0
        m = verify_fgemv_bitrate(kv, M=32, K=512, extreme_scale=False)
        print(f"   KV={kv} ({bpw:.3f} bpw): B=1 std rel-L2={m['B=1 std'][0]:.3e} | "
              f"B=1 ksplit rel-L2={m['B=1 ksplit'][0]:.3e} | B=4 rel-L2={m['B=4'][0]:.3e}  [PASS]")

    print("\n4. Hadamard-Dual Fused GEMV Parity with Extreme 0x7BFF Scales (32 x 512, RMS=1e12 clamped):")
    for kv in (4, 5, 6, 8):
        bpw = (8 * kv * 8 + 16) / 128.0
        m = verify_fgemv_bitrate(kv, M=32, K=512, extreme_scale=True)
        print(f"   KV={kv} ({bpw:.3f} bpw): B=1 std rel-L2={m['B=1 std'][0]:.3e} | "
              f"B=1 ksplit rel-L2={m['B=1 ksplit'][0]:.3e} | B=4 rel-L2={m['B=4'][0]:.3e} | 0 NaNs  [PASS]")

    print("\n5. Hadamard-Dual Fused GEMV Full Qwen4-35B-A3B MoE Geometry (512 x 2048, 1,048,576 weights):")
    for kv in (4, 5, 6, 8):
        bpw = (8 * kv * 8 + 16) / 128.0
        m = verify_fgemv_bitrate(kv, M=512, K=2048, extreme_scale=False)
        print(f"   KV={kv} ({bpw:.3f} bpw): B=1 std rel-L2={m['B=1 std'][0]:.3e} | "
              f"B=1 ksplit rel-L2={m['B=1 ksplit'][0]:.3e} | B=4 rel-L2={m['B=4'][0]:.3e} | 0 NaNs  [PASS]")

    print("\nALL PARITY & TQT-CLAMP-1 CHECKS PASSED: 0 bitdiff decode, rel-L2 < 1e-5 fused GEMV, 0 NaNs!")


if __name__ == "__main__":
    main()
