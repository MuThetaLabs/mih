#!/usr/bin/env python3
"""Offline 1-thread CPU test suite for the staged public TQT flagship repository."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))

import naming_audit  # noqa: E402
from tqt import kv_codec, rebalance, spec, tier_policy, viterbi  # noqa: E402


def test_tqt_c2_bit_exact_across_kv345_and_0x7bff_clamp():
    rng = np.random.default_rng(2026)
    for kv in (3, 4, 5):
        w = rng.normal(0.0, 0.08, size=(6, 128)).astype(np.float32)
        codes, scales, w_hat = viterbi.encode_blocks_c2(w, kv=kv, n_cand=1, rot=True)
        for b in range(6):
            ref = np.array(
                spec.decode_block(codes[b].tobytes(), int(scales[b]), kv, "c2", rot=True),
                dtype=np.float32,
            )
            assert float(np.max(np.abs(w_hat[b] - ref))) == 0.0
        # TQT-CLAMP-1 overflow safety at RMS = 1e12
        _, sh, wh = viterbi.encode_blocks_c2(np.full((2, 128), 1e12, dtype=np.float32), kv=kv, rot=True)
        assert np.all(sh == np.uint16(0x7BFF))
        assert np.all(np.isfinite(wh))


def test_hadamard_dual_gemv_and_kv_attention_parity():
    rng = np.random.default_rng(7)
    Q = rng.normal(0.0, 0.5, size=(4, 256)).astype(np.float32)
    K = rng.normal(0.0, 0.4, size=(32, 256)).astype(np.float32)
    V = rng.normal(0.0, 0.4, size=(32, 256)).astype(np.float32)

    for kv in (4, 5):
        sealed = kv_codec.seal_kv_cache_tqt(K, V, kv=kv, page_size=16, use_lsa=True, lsa_rank=16)
        k_mat, v_mat = kv_codec.materialize_kv_cache_tqt(sealed)
        lg_mat, out_mat = kv_codec.reference_materialized_attention(Q, k_mat, v_mat)
        lg_dual, out_dual = kv_codec.hadamard_dual_direct_attention(Q, sealed)
        assert float(np.max(np.abs(lg_dual - lg_mat))) < 5e-5
        assert float(np.max(np.abs(out_dual - out_mat))) < 1e-5


def test_qi1_rebalance_transforms_and_block_ldlq():
    rng = np.random.default_rng(19)
    shared = rng.normal(0.0, 0.05, size=(16, 256))
    w = (rng.uniform(0.6, 1.4, size=(4, 1, 1)) * shared[None] + rng.normal(0.0, 0.02, size=(4, 16, 256))).astype(np.float32)
    sk, resid = rebalance.fit_shared_expert_skeleton(w, k_skel=1, simulate_bf16_storage=True)
    assert sk.explained_var_frac > 0.50
    assert float(np.max(np.abs((sk.reconstruct_skeleton() + resid) - w))) < 1e-6

    rot = rebalance.TwoSidedOrthogonalRotator(16, 256, seed=99)
    assert float(np.max(np.abs(rot.inverse_weight(rot.forward_weight(w)) - w.astype(np.float64)))) < 1e-12

    X = rng.normal(0.0, 1.0, size=(300, 256)) * np.linspace(2.5, 0.3, 256)[None, :]
    H = (X.T @ X) / 300.0
    w_rot = rot.forward_weight(resid[0]).astype(np.float32)
    H_rot = rot.forward_hessian(H)
    _, _, w_plain = viterbi.encode_blocks_c2(w_rot.reshape(-1, 128), kv=3, rot=True)
    _, _, w_ldlq = rebalance.quantize_matrix_tqt_block_ldlq(w_rot, H_rot, kv=3, use_hscale_refine=True)
    l_plain = rebalance.hessian_proxy_loss(w_rot, w_plain.reshape(w_rot.shape), H_rot)
    l_ldlq = rebalance.hessian_proxy_loss(w_rot, w_ldlq, H_rot)
    assert l_ldlq["h_rel_mse"] < l_plain["h_rel_mse"]


def test_ssd_endurance_3_rules():
    ctrl = tier_policy.FourTierKvController(512 * 1024, 2 * 1024 * 1024, 10 * 1024 * 1024)
    for i in range(40):
        ctrl.append_active_decode_page(tier_policy.KvPageRecord(f"p{i}", "s0", i * 64, (i + 1) * 64, 128 * 1024, "vram"))
    assert ctrl.audit_summary()["ssd_writes_during_decode"] == 0
    with pytest.raises(tier_policy.SSDPolicyViolationError):
        ctrl.append_active_decode_page(tier_policy.KvPageRecord("bad", "s0", 0, 64, 128 * 1024, "vram"), allow_ssd_spill=True)
    tbw = tier_policy.verify_ssd_tbw_endurance(drive_tbw=600.0, checkpoints_per_day=10.0, waf=1.5)
    assert tbw["rule3_pass"] is True
    assert tbw["codecs"]["lsa32_tqt_kv_2p625"]["lifetime_years_600tbw"] > 100.0
    assert tbw["codecs"]["lsa32_tqt_kv_2p125"]["lifetime_years_600tbw"] > 100.0


def test_lean_specs_present_with_zero_sorry():
    """r2: the discharged specifications (lean/VERIFICATION.md): 0 sorry / admit / native_decide / bv_decide in code,
    no axiom declaration, the axiom audit lists all 24 stated theorems, and the code equals the kernel-checked files."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import lean_code_hash  # noqa: E402

    total = 0
    for name in ("TqtDecodeSpec.lean", "TqtFusedGemvSpec.lean", "TqtAxioms.lean"):
        code = lean_code_hash.strip_comments((ROOT / "lean" / name).read_text(encoding="utf-8"))
        assert not re.findall(r"(sorry|admit|native_decide|bv_decide)", code), name
        assert not re.findall(r"^\s*axiom\s", code, re.M), name
        total += len(re.findall(r"^theorem\s", code, re.M))
    assert total == 65, total                       # 42 + 23 theorems / lemmas
    axioms = (ROOT / "lean" / "TqtAxioms.lean").read_text(encoding="utf-8")
    assert len(re.findall(r"^#print axioms ", axioms, re.M)) == 24
    log = (ROOT / "lean" / "transcripts" / "axioms.log").read_text(encoding="utf-8")
    deps = re.findall(r"depends on axioms: \[([^\]]*)\]", log)
    assert len(deps) + log.count("does not depend on any axioms") == 24
    assert all(set(d.replace(" ", "").split(",")) <= {"propext", "Classical.choice", "Quot.sound"} for d in deps)
    assert "Build completed successfully" in (ROOT / "lean" / "transcripts" / "build.log").read_text(encoding="utf-8")
    assert lean_code_hash.main(["--check"]) == 0


def test_cuda_sources_present_and_clean():
    expected_cu = [
        "csrc/tqt_sub4_encode.cu",
        "csrc/tqt_sub4_decode.cu",
        "csrc/tqt_fgemv2.cu",
        "csrc/tqt_sub4_fused_gemv.cu",
        "csrc/tqt_kv_dual_attn.cu",
        "csrc/ref_host.cpp",
    ]
    for rel in expected_cu:
        p = ROOT / rel
        assert p.is_file(), f"Missing {rel}"
        txt = p.read_text(encoding="utf-8")
        assert txt.count("{") == txt.count("}"), f"Unbalanced braces in {rel}"


def test_public_repo_hygiene_and_lean_trust():
    assert naming_audit.main() == 0
