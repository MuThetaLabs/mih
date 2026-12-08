#!/usr/bin/env python3
"""CPU tests of TQT-KV 64-token open-block sealing (python/tqt/kv_seal_r2.py), the host analogue of the device tests
T1-T12 in tests/cuda/kv_tqt_test.cu.  No GPU (TQT_FORBID_GPU=1 is honoured by the whole suite).

The bookkeeping tests (staging, sealed_end, the sink, rollback, rewind hydration, park / restore) use the fast scalar
stand-in codec; the decode and the mean-centering tests use the real TQT-c2 decoder / Viterbi encoder.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from tqt import kv_codec, kv_seal_r2 as S, spec, viterbi  # noqa: E402

H = 1


def data(T: int, seed: int = 20261206, bias: float = 3.0):
    """Rotated K, V [T, H, 256] with a strong per-channel DC bias (as real K / V have)."""
    rng = np.random.default_rng(seed)
    b = bias * rng.standard_normal((H, 256)).astype(np.float32)
    K = b[None] + rng.standard_normal((T, H, 256)).astype(np.float32)
    V = 0.5 * b[None] + rng.standard_normal((T, H, 256)).astype(np.float32)
    rot = lambda x: kv_codec.rot128_forward_lane_f32(x.reshape(-1, 128)).reshape(x.shape).astype(np.float32)
    return rot(K), rot(V)


def fp16(x):
    return np.asarray(x, np.float32).astype(np.float16).astype(np.float32)


def exact(layer, K, c0, c1):
    k, _ = layer.read(range(c0, c1))
    return bool(np.array_equal(k, fp16(K[c0:c1])))


def steps(layer, p0, n, K, V):
    layer.append_steps(range(p0, p0 + n), K[p0:p0 + n], V[p0:p0 + n])


# ---------------------------------------------------------------- T1 / T2 / T3: decode and rotation
def test_t1_t2_decode_bit_exact_and_clamp1():
    rng = np.random.default_rng(12345)
    adv = [0x3C00, 0x3800, 0x7BFF, 0x7C00, 0xFC00, 0x7E00, 0xFFFF, 0x0000]
    for kv in (4, 5):
        codes = rng.integers(0, 256, size=(16, 8 * kv), dtype=np.uint8)
        scales = np.array([adv[i % 8] for i in range(16)], dtype=np.uint16)
        got = S.decode_rows_clamped(codes, scales, kv)
        assert np.all(np.isfinite(got)), "TQT-CLAMP-1 must keep every decoded value finite"
        for i in range(16):
            ref = np.array(spec.decode_block(codes[i].tobytes(), S.clamp_scale_bits(int(scales[i])), kv, "c2", rot=False),
                           dtype=np.float32)
            assert np.array_equal(got[i], ref)
        assert S.bytes_per_head(kv) == {4: 68, 5: 84}[kv]


def test_t3_r128_round_trip():
    x = np.random.default_rng(77777).standard_normal((8, 128)).astype(np.float32)
    y = kv_codec.unrot128_lane_f32(kv_codec.rot128_forward_lane_f32(x))
    assert float(np.max(np.abs(x - y))) < 1e-5


# ---------------------------------------------------------------- T4: per-block mean centering (real Viterbi encoder)
def test_t4_mean_centering_gain_on_dc_biased_kv():
    K, V = data(64)
    plain = S.TqtKvStagedLayer(H, 128, codec=S.viterbi_codec(4), center=False)
    cent = S.TqtKvStagedLayer(H, 128, codec=S.viterbi_codec(4), center=True)
    for layer in (plain, cent):
        layer.append_batch(0, K, V)
    # read the sealed block back through the pool (cells >= 64 would be the stage: compare the pool for cells 0..63)
    p = plain.pool[0, :64] + plain.mu[0, 0].astype(np.float32)
    c = cent.pool[0, :64] + cent.mu[0, 0].astype(np.float32)
    s_plain, s_cent = S.sqnr_db(K, p), S.sqnr_db(K, c)
    assert s_cent - s_plain >= 6.0, (s_plain, s_cent)   # the device measured +9.77 dB on such data


# ---------------------------------------------------------------- T6-T9: staging, rollback, continuation, rewind
def test_t6_stage_and_boundary_seal():
    K, V = data(256)
    L = S.TqtKvStagedLayer(H, 256)
    L.append_batch(0, K[:50], V[:50])
    assert L.sealed_end == 0 and L.seals == 0
    for p in range(50, 80):
        steps(L, p, 1, K, V)
    assert L.sealed_end == 64 and L.seals == 1
    assert exact(L, K, 0, 80)                       # sink [0, 64) and open block [64, 80) exact FP16


def test_t7_mtp_rollback_across_boundary():
    K, V = data(256)
    poison = np.full((4, H, 256), 7.5, np.float32)
    L = S.TqtKvStagedLayer(H, 256)
    L.append_batch(0, K[:62], V[:62])
    L.append_steps(range(62, 66), poison, poison)   # a 4-token draft window, all rejected
    assert L.sealed_end == 64                       # the rejected draft sealed block 0
    for p in (62, 63, 64):
        steps(L, p, 1, K, V)
    assert L.sealed_end == 64 and exact(L, K, 0, 65)


def test_t8_prefill_continuation():
    K, V = data(256)
    L = S.TqtKvStagedLayer(H, 256)
    L.append_batch(0, K[:50], V[:50])
    L.append_batch(50, K[50:250], V[50:250])
    assert L.sealed_end == 192 and L.seals == 3
    assert exact(L, K, 0, 64) and exact(L, K, 192, 250)
    k, _ = L.read(range(64, 192))
    assert S.sqnr_db(K[64:192], k) > 25.0           # the scalar stand-in codec: the bookkeeping, not the codec, is tested


def test_t9_live_rewind_hydrates_sealed_block():
    K, V = data(256)
    L = S.TqtKvStagedLayer(H, 256)
    L.append_batch(0, K[:50], V[:50])
    L.append_batch(50, K[50:250], V[50:250])
    L.append_batch(94, K[94:144], V[94:144])        # rewind into sealed block 1 (its stage half holds block 3)
    assert L.sealed_end == 128
    k, _ = L.read(range(64, 94))
    assert S.sqnr_db(K[64:94], k) > 25.0
    assert not np.array_equal(L.stage[0, 0:30], L.stage[0, 64:94])   # rows were rebuilt, not left as block 3's


# ---------------------------------------------------------------- T10-T12: the stage-half block tags
def test_t10_rejected_draft_seal_keeps_exact_rows():
    K, V = data(256)
    poison = np.full((9, H, 256), -6.25, np.float32)
    L = S.TqtKvStagedLayer(H, 256)
    L.append_batch(0, K[:120], V[:120])
    L.append_steps(range(120, 129), poison, poison)  # seals block 1 with poisoned rows; sealed_end 128 > 120 accepted
    assert L.sealed_end == 128
    L.append_batch(120, K[120:126], V[120:126])      # the next prompt part re-reads inside block 1
    assert L.sealed_end == 64
    assert exact(L, K, 64, 126)                       # exact FP16, not rows decoded from the poisoned seal


def test_t11_verify_window_rewind_across_two_blocks():
    K, V = data(256)
    L = S.TqtKvStagedLayer(H, 256)
    L.append_batch(0, K[:200], V[:200])               # stage half 1 now holds block 3
    stale = L.stage[0, 64:70].astype(np.float32).copy()
    steps(L, 70, 1, K, V)                             # a verify window at 70, inside sealed block 1
    assert L.sealed_end == 64
    k, _ = L.read(range(64, 70))
    assert S.sqnr_db(K[64:70], k) > 25.0
    assert S.sqnr_db(K[64:70], stale) < 12.0          # what an un-hydrated read would have returned


def test_t12_block0_rewind_copies_the_sink():
    K, V = data(256)
    L = S.TqtKvStagedLayer(H, 256)
    L.append_batch(0, K[:200], V[:200])
    steps(L, 200, 1, K, V)
    for p in range(128, 136):                         # half 0 now holds block 2
        steps(L, p, 1, K, V)
    assert L.tag(0) == 2
    L.append_batch(30, K[30:34], V[30:34])
    assert L.tag(0) == 0 and L.sealed_end == 0
    assert np.array_equal(L.stage[0, 0:34].astype(np.float32), fp16(K[0:34]))


# ---------------------------------------------------------------- park / restore
def test_park_restore_is_byte_exact():
    K, V = data(256)
    L = S.TqtKvStagedLayer(H, 256)
    L.append_batch(0, K[:150], V[:150])
    snap = L.snapshot()
    before = L.read(range(0, 150))
    other = S.TqtKvStagedLayer(H, 256)               # another conversation's leftovers
    other.append_batch(0, K[100:250][::-1].copy(), V[100:250][::-1].copy())
    other.restore(snap)
    for key in ("pool", "mu", "stage", "ctl"):
        assert np.array_equal(getattr(other, key), snap[key])
    after = other.read(range(0, 150))
    assert np.array_equal(before[0], after[0]) and np.array_equal(before[1], after[1])


# ---------------------------------------------------------------- n_cand 1..5 (encoder API)
def test_viterbi_n_cand_1_to_5_decode_parity_and_monotone_loss():
    w = np.random.default_rng(43).normal(0.0, 0.08, size=(4, 128)).astype(np.float32)
    prev = np.inf
    for n_cand in range(1, 6):
        codes, scales, w_hat = viterbi.encode_blocks_c2(w, kv=5, n_cand=n_cand, rot=True)
        dec = viterbi.decode_blocks_c2(codes, scales, 5, rot=True)
        assert np.array_equal(dec, w_hat)
        loss = float(np.sum((w.astype(np.float64) - w_hat) ** 2))
        assert loss <= prev + 1e-12                   # nested candidate sets: never worse
        prev = loss
