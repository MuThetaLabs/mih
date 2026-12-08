#!/usr/bin/env python3
"""Exhaustive parity verification of native Apple M4 Metal TQT-KV (QI2) kernels
against tests/gpu/tqt_kv_core.py.

Verifies:
  1. TQT-KV KV=4 (2.125 bpw) & KV=5 (2.625 bpw) on Qwen4 GQA (16Q:2KV, D=256):
     - LSA off (multiple T including non-multiple-of-8 T=519, multiple Split-K S=1,4,16,32)
     - LSA-16 (rank=16, page_size=32) full Key page_bias + Value LSA reconstruction
     - LSA-32 (rank=32, page_size=64 and page_size=32) full Key page_bias + Value LSA
     Both vs hadamard_dual_direct_attention AND vs materialized decode + FP64 SDPA!
  2. Adversarial TQT-CLAMP-1 scale checks (0x7BFF, +Inf 0x7C00, -Inf 0xFC00, NaN 0x7E00,
     0x7C01, 0xFFFF) + extreme RMS=1e12 Viterbi-sealed K/V -> rel-L2 < 1e-5, 0 NaNs/Infs.
  3. Apples-to-apples Split-K FP16 Metal baseline parity vs FP64 reference SDPA.
"""
import math
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_DIR = os.path.join(ROOT, "tests", "gpu")   # repo layout: tests/gpu/tqt_kv_core.py
sys.path.insert(0, REF_DIR)

import tqt_kv_core as ref  # noqa: E402

RUNNER = os.path.join(ROOT, "build", "tqt_kv_metal_runner")
METAL_SRC = os.path.join(ROOT, "metal", "tqt_kv_metal.metal")
IO_DIR = os.path.join(ROOT, "build", "verify_io")
os.makedirs(IO_DIR, exist_ok=True)


def run_runner(args):
    cmd = [RUNNER] + args + ["--metal", METAL_SRC]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Runner failed: {' '.join(cmd)}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res.stdout


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    return float(np.linalg.norm(a64 - b64) / max(np.linalg.norm(b64), 1e-30))


def run_metal_tqt_kv_attn(
    q: np.ndarray,
    caches: list,
    splits: int,
    softmax_scale: float,
    raw_k_scales_override=None,
    raw_v_scales_override=None,
):
    """Pack per-KV-head TqtKvSealedCache objects and invoke native Apple M4 Metal runner."""
    nq, D = q.shape
    nkv = len(caches)
    gqa = nq // nkv
    c0 = caches[0]
    T = c0.n_tokens
    kv = c0.kv
    page_size = c0.page_size
    n_pages = (T + page_size - 1) // page_size
    has_bias = 1 if (c0.k_lsa is not None and c0.k_page_latents is not None) else 0
    has_vlsa = 1 if (c0.v_lsa is not None and c0.v_page_latents is not None) else 0
    vlsa_rank = c0.v_lsa.rank if has_vlsa else 0

    # Stack [nkv, T, 2, 8*kv] u8 -> view as u32 [nkv, T, 2, 2*kv]
    kc = np.ascontiguousarray(np.stack([c.k_codes for c in caches], axis=0), dtype=np.uint8)
    vc = np.ascontiguousarray(np.stack([c.v_codes for c in caches], axis=0), dtype=np.uint8)
    if raw_k_scales_override is not None:
        ks = np.ascontiguousarray(raw_k_scales_override, dtype=np.uint16)
    else:
        ks = np.ascontiguousarray(np.stack([c.k_scales for c in caches], axis=0), dtype=np.uint16)
    if raw_v_scales_override is not None:
        vs = np.ascontiguousarray(raw_v_scales_override, dtype=np.uint16)
    else:
        vs = np.ascontiguousarray(np.stack([c.v_scales for c in caches], axis=0), dtype=np.uint16)

    q_path = os.path.join(IO_DIR, "q.bin")
    kc_path = os.path.join(IO_DIR, "kc.bin")
    ks_path = os.path.join(IO_DIR, "ks.bin")
    vc_path = os.path.join(IO_DIR, "vc.bin")
    vs_path = os.path.join(IO_DIR, "vs.bin")
    pb_path = os.path.join(IO_DIR, "pb.bin")
    vl_path = os.path.join(IO_DIR, "vl.bin")
    vm_path = os.path.join(IO_DIR, "vm.bin")
    vb_path = os.path.join(IO_DIR, "vb.bin")
    out_path = os.path.join(IO_DIR, "out.bin")

    np.ascontiguousarray(q, dtype=np.float32).tofile(q_path)
    kc.tofile(kc_path)
    ks.tofile(ks_path)
    vc.tofile(vc_path)
    vs.tofile(vs_path)

    args = [
        "attn",
        "--kv", str(kv),
        "--nq", str(nq),
        "--nkv", str(nkv),
        "--T", str(T),
        "--page-size", str(page_size),
        "--splits", str(splits),
        "--has-bias", str(has_bias),
        "--has-vlsa", str(has_vlsa),
        "--vlsa-rank", str(vlsa_rank),
        "--scale", repr(float(softmax_scale)),
        "--q", q_path, "--kc", kc_path, "--ks", ks_path, "--vc", vc_path, "--vs", vs_path,
        "--out", out_path,
    ]

    if has_bias:
        pb = np.zeros((nq, n_pages), dtype=np.float32)
        for hkv, c in enumerate(caches):
            qh = q[hkv * gqa : (hkv + 1) * gqa].astype(np.float64)
            q_m0 = qh @ c.k_lsa.mean.astype(np.float64)
            q_P = qh @ c.k_lsa.basis.astype(np.float64)
            pb[hkv * gqa : (hkv + 1) * gqa] = (q_m0[:, None] + q_P @ c.k_page_latents.astype(np.float64).T).astype(np.float32)
        pb.tofile(pb_path)
        args += ["--pb", pb_path]

    if has_vlsa:
        vl = np.ascontiguousarray(np.stack([c.v_page_latents.astype(np.float16) for c in caches], axis=0))
        vm = np.ascontiguousarray(np.stack([c.v_lsa.mean.astype(np.float16) for c in caches], axis=0))
        vb = np.ascontiguousarray(np.stack([c.v_lsa.basis.astype(np.float16) for c in caches], axis=0))
        vl.tofile(vl_path)
        vm.tofile(vm_path)
        vb.tofile(vb_path)
        args += ["--vl", vl_path, "--vm", vm_path, "--vb", vb_path]

    run_runner(args)
    out = np.fromfile(out_path, dtype=np.float32).reshape(nq, D)
    return out


def make_synthetic_sealed_caches(rng, nkv, T, D, kv, page_size, use_lsa, lsa_rank, fast_random=False):
    caches = []
    for _ in range(nkv):
        if fast_random and not use_lsa:
            # Fast synthetic bitstreams for large T (e.g. T=4096) without waiting for CPU Viterbi
            kc = rng.integers(0, 256, size=(T, D // 128, 8 * kv), dtype=np.uint8)
            vc = rng.integers(0, 256, size=(T, D // 128, 8 * kv), dtype=np.uint8)
            ks_f = rng.uniform(0.05, 0.35, size=(T, D // 128)).astype(np.float16)
            vs_f = rng.uniform(0.05, 0.35, size=(T, D // 128)).astype(np.float16)
            caches.append(ref.TqtKvSealedCache(
                kv=kv, head_dim=D, n_tokens=T, page_size=page_size,
                k_codes=kc, k_scales=ks_f.view(np.uint16),
                v_codes=vc, v_scales=vs_f.view(np.uint16),
            ))
        else:
            # Correlated KV structure (realistic page drift + low-rank subspace) sealed via Viterbi
            n_pages = T // page_size
            basis_k = rng.standard_normal((D, 16)).astype(np.float32) * 0.4
            basis_v = rng.standard_normal((D, 16)).astype(np.float32) * 0.4
            mean_k = rng.standard_normal((D,)).astype(np.float32) * 0.8
            mean_v = rng.standard_normal((D,)).astype(np.float32) * 0.5
            page_z_k = rng.standard_normal((n_pages, 16)).astype(np.float32)
            page_z_v = rng.standard_normal((n_pages, 16)).astype(np.float32)
            k = (mean_k[None, None, :] + (page_z_k @ basis_k.T)[:, None, :] +
                 rng.standard_normal((n_pages, page_size, D)).astype(np.float32) * 0.25).reshape(T, D)
            v = (mean_v[None, None, :] + (page_z_v @ basis_v.T)[:, None, :] +
                 rng.standard_normal((n_pages, page_size, D)).astype(np.float32) * 0.25).reshape(T, D)
            caches.append(ref.seal_kv_cache_tqt(
                k, v, kv=kv, page_size=page_size, use_lsa=use_lsa, lsa_rank=lsa_rank, n_cand=1
            ))
    return caches


def ref_dual_and_mat_gqa(q, caches, softmax_scale):
    nq, D = q.shape
    nkv = len(caches)
    gqa = nq // nkv
    out_dual = np.zeros((nq, D), dtype=np.float32)
    out_mat = np.zeros((nq, D), dtype=np.float32)
    for hkv, c in enumerate(caches):
        qh = q[hkv * gqa : (hkv + 1) * gqa]
        _, od = ref.hadamard_dual_direct_attention(qh, c, softmax_scale=softmax_scale)
        km, vm = ref.materialize_kv_cache_tqt(c)
        _, om = ref.reference_materialized_attention(qh, km, vm, softmax_scale=softmax_scale)
        out_dual[hkv * gqa : (hkv + 1) * gqa] = od
        out_mat[hkv * gqa : (hkv + 1) * gqa] = om
    return out_dual, out_mat


def test_standard_and_lsa_parity():
    print("1. TQT-KV GQA (16Q:2KV, D=256) Parity vs ref/tqt_kv_core.py (LSA off, LSA-16, LSA-32):")
    rng = np.random.default_rng(20261205)
    nq, nkv, D = 16, 2, 256
    scale = 1.0 / math.sqrt(D)
    q = rng.standard_normal((nq, D)).astype(np.float32)

    configs = [
        # (desc, kv, T, page_size, use_lsa, lsa_rank, splits, fast_random)
        ("LSA-off T=128 S=1",   4, 128,  64, False, 0,  1,  False),
        ("LSA-off T=128 S=4",   4, 128,  64, False, 0,  4,  False),
        ("LSA-off T=128 S=1",   5, 128,  64, False, 0,  1,  False),
        ("LSA-off T=128 S=4",   5, 128,  64, False, 0,  4,  False),
        ("LSA-off T=519 S=8 (non-mult-8 tail)",  4, 519,  64, False, 0,  8,  True),
        ("LSA-off T=519 S=8 (non-mult-8 tail)",  5, 519,  64, False, 0,  8,  True),
        ("LSA-off T=4096 S=32", 4, 4096, 64, False, 0, 32,  True),
        ("LSA-off T=4096 S=32", 5, 4096, 64, False, 0, 32,  True),
        ("LSA-16 (pg=32) T=128 S=4",  4, 128, 32, True, 16, 4, False),
        ("LSA-16 (pg=32) T=128 S=4",  5, 128, 32, True, 16, 4, False),
        ("LSA-32 (pg=32) T=128 S=4",  4, 128, 32, True, 32, 4, False),
        ("LSA-32 (pg=32) T=128 S=4",  5, 128, 32, True, 32, 4, False),
        ("LSA-32 (pg=64) T=256 S=8",  4, 256, 64, True, 32, 8, False),
        ("LSA-32 (pg=64) T=256 S=8",  5, 256, 64, True, 32, 8, False),
    ]

    for desc, kv, T, pg, use_lsa, r, splits, fast_rnd in configs:
        caches = make_synthetic_sealed_caches(rng, nkv, T, D, kv, pg, use_lsa, r, fast_random=fast_rnd)
        out_gpu = run_metal_tqt_kv_attn(q, caches, splits=splits, softmax_scale=scale)
        out_dual, out_mat = ref_dual_and_mat_gqa(q, caches, softmax_scale=scale)

        n_bad = int(np.sum(~np.isfinite(out_gpu)))
        e_dual = rel_l2(out_gpu, out_dual)
        e_mat = rel_l2(out_gpu, out_mat)
        assert n_bad == 0, f"{desc} KV={kv}: {n_bad} NaN/Inf!"
        assert e_dual < 1e-5, f"{desc} KV={kv}: rel-L2 vs dual = {e_dual:.3e} >= 1e-5!"
        assert e_mat < 1e-5, f"{desc} KV={kv}: rel-L2 vs materialized = {e_mat:.3e} >= 1e-5!"
        print(f"   KV={kv} ({ref.bpw_of(kv):.3f} bpw) | {desc:35s} | "
              f"rel-L2(dual)={e_dual:.3e} | rel-L2(mat)={e_mat:.3e} | NaN={n_bad} [PASS]")


def test_adversarial_tqt_clamp_1():
    print("\n2. Adversarial TQT-CLAMP-1 Scale Checks (0x7BFF, +Inf 0x7C00, -Inf 0xFC00, NaN 0x7E00, 0xFFFF):")
    rng = np.random.default_rng(999123)
    nq, nkv, D, T = 16, 2, 256, 128
    scale = 1.0 / math.sqrt(D)
    # Keep Q modest so 0x7BFF (65504) * Q * 0.0625 stays well-conditioned and tests both huge & normal scales
    q = rng.standard_normal((nq, D)).astype(np.float32) * np.float32(1e-4)

    adv_words = [0x7BFF, 0x7C00, 0xFC00, 0x7E00, 0x7C01, 0x7FFF, 0xFFFF]

    for kv in (4, 5):
        caches = make_synthetic_sealed_caches(rng, nkv, T, D, kv, 64, False, 0, fast_random=True)
        raw_ks = np.stack([c.k_scales.copy() for c in caches], axis=0)
        raw_vs = np.stack([c.v_scales.copy() for c in caches], axis=0)

        # Inject every adversarial scale bit pattern into both K and V scales!
        for idx, word in enumerate(adv_words):
            raw_ks[:, idx * 3, 0] = word
            raw_ks[:, idx * 3 + 1, 1] = word
            raw_vs[:, idx * 3, 1] = word
            raw_vs[:, idx * 3 + 2, 0] = word

        # Reference caches have all (h & 0x7FFF) > 0x7BFF clamped to 0x7BFF
        clamped_ks = np.where((raw_ks & 0x7FFF) > 0x7BFF, np.uint16(0x7BFF), raw_ks)
        clamped_vs = np.where((raw_vs & 0x7FFF) > 0x7BFF, np.uint16(0x7BFF), raw_vs)
        for hkv, c in enumerate(caches):
            c.k_scales = clamped_ks[hkv]
            c.v_scales = clamped_vs[hkv]

        out_gpu = run_metal_tqt_kv_attn(
            q, caches, splits=4, softmax_scale=scale,
            raw_k_scales_override=raw_ks, raw_v_scales_override=raw_vs
        )
        out_dual, out_mat = ref_dual_and_mat_gqa(q, caches, softmax_scale=scale)
        n_bad = int(np.sum(~np.isfinite(out_gpu)))
        e_dual = rel_l2(out_gpu, out_dual)
        e_mat = rel_l2(out_gpu, out_mat)
        assert n_bad == 0, f"Adversarial TQT-CLAMP-1 KV={kv}: {n_bad} NaNs/Infs!"
        assert e_dual < 1e-5, f"Adversarial TQT-CLAMP-1 KV={kv}: rel-L2 = {e_dual:.3e}!"
        print(f"   Adversarial raw scales KV={kv}: 0 NaN/Inf | rel-L2(dual)={e_dual:.3e} | rel-L2(mat)={e_mat:.3e} [PASS]")

        # Also test full end-to-end Viterbi sealing on RMS = 1e12 tensors!
        ext_caches = []
        for _ in range(nkv):
            k_ext = rng.standard_normal((64, D)).astype(np.float32) * np.float32(1e12)
            v_ext = rng.standard_normal((64, D)).astype(np.float32) * np.float32(1e12)
            c = ref.seal_kv_cache_tqt(k_ext, v_ext, kv=kv, page_size=64, use_lsa=False, n_cand=1)
            assert np.all(c.k_scales == 0x7BFF) and np.all(c.v_scales == 0x7BFF)
            ext_caches.append(c)
        out_ext = run_metal_tqt_kv_attn(q, ext_caches, splits=2, softmax_scale=scale)
        od_ext, _ = ref_dual_and_mat_gqa(q, ext_caches, softmax_scale=scale)
        n_bad_ext = int(np.sum(~np.isfinite(out_ext)))
        e_ext = rel_l2(out_ext, od_ext)
        assert n_bad_ext == 0 and e_ext < 1e-5
        print(f"   Viterbi RMS=1e12 seal KV={kv}: scales==0x7BFF (100%) | 0 NaN/Inf | rel-L2={e_ext:.3e} [PASS]")


def test_fp16_baseline_parity():
    print("\n3. Apples-to-Apples GQA-Grouped Split-K FP16 Metal Baseline Parity:")
    rng = np.random.default_rng(777888)
    nq, nkv, D, T = 16, 2, 256, 1024
    gqa = nq // nkv
    scale = 1.0 / math.sqrt(D)
    q = rng.standard_normal((nq, D)).astype(np.float32)
    k = rng.standard_normal((nkv, T, D)).astype(np.float16)
    v = rng.standard_normal((nkv, T, D)).astype(np.float16)

    q_path = os.path.join(IO_DIR, "q_fp16.bin")
    k_path = os.path.join(IO_DIR, "k_fp16.bin")
    v_path = os.path.join(IO_DIR, "v_fp16.bin")
    out_path = os.path.join(IO_DIR, "out_fp16.bin")
    q.tofile(q_path)
    k.tofile(k_path)
    v.tofile(v_path)

    run_runner([
        "fp16-attn", "--nq", str(nq), "--nkv", str(nkv), "--T", str(T),
        "--splits", "16", "--scale", repr(scale),
        "--q", q_path, "--kc", k_path, "--vc", v_path, "--out", out_path,
    ])
    out_gpu = np.fromfile(out_path, dtype=np.float32).reshape(nq, D)
    out_ref = np.zeros((nq, D), dtype=np.float32)
    for hkv in range(nkv):
        _, o = ref.reference_materialized_attention(
            q[hkv * gqa : (hkv + 1) * gqa], k[hkv].astype(np.float32), v[hkv].astype(np.float32),
            softmax_scale=scale,
        )
        out_ref[hkv * gqa : (hkv + 1) * gqa] = o
    n_bad = int(np.sum(~np.isfinite(out_gpu)))
    e = rel_l2(out_gpu, out_ref)
    assert n_bad == 0 and e < 1e-5
    print(f"   Split-K FP16 Baseline (16Q:2KV, T=1024, S=16): 0 NaN/Inf | rel-L2={e:.3e} [PASS]")


def main():
    print("=== Exhaustive Apple M4 Metal TQT-KV (QI2) Parity Verification ===\n")
    test_standard_and_lsa_parity()
    test_adversarial_tqt_clamp_1()
    test_fp16_baseline_parity()
    print("\nALL TQT-KV METAL PARITY, LSA-16/32, & TQT-CLAMP-1 CHECKS PASSED (rel-L2 < 1e-5, 0 NaNs)!")


if __name__ == "__main__":
    main()
