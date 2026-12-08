#!/usr/bin/env python3
"""The Lean files cannot be checked here (no Lean toolchain on the test host; zero installs).  This test does what can be done:
L1-L6 transliterate the computable definitions of lean/TqtFusedGemvSpec.lean and check its decidable statements
exhaustively (the duality exactly, in Fractions); L7 audits both Lean files (theorems, `sorry`, `native_decide`) and
requires every theorem closed by `sorry` to have an entry in lean/SORRY-DISCHARGE-PLAN.md.
   python3 -I -B tests/test_lean_defs.py
L1 decoderButterfly = stage 6 * ... * stage 0 == sylvester (the decoder's 7 butterfly stages ARE the Sylvester H)
L2 sylvester_transpose, sylvester_mul_self (H = H^T, H H = 128 I); `signs` == the decoder's S1 sign_neg
L3 decoder_duality: <c (D H) r, x> == <r, c (H D) x> exactly on random rational r, x, c = the FP32 constant's value;
   and the stage-built decoder equals the reference spec's (python/tqt/spec.py) exact un-rotation (tests of fused-r1 X1)
L4 clamp1_finite, clamp1_id_of_finite, clamp1_bound on all 65,536 patterns
L5 decode_partial_sums_lt; decode_entry_abs_le on 2,000 random vectors at the extreme bound B
L6 fmaChain_error on 2,000 random chains with exact binary32 RN rounding (u = 2^-24): the stated bound holds
L7 sorry audit"""
import importlib.util
import os
import random
import re
import struct
import sys
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def popc(n):
    return bin(n).count("1")


def sylvester():
    return [[1 if popc(i & j) % 2 == 0 else -1 for j in range(128)] for i in range(128)]


def stage(b):
    M = [[0] * 128 for _ in range(128)]
    for i in range(128):
        p = i ^ (1 << b)
        if (i >> b) % 2 == 0:
            M[i][i] += 1
            M[i][p] += 1
        else:
            M[i][p] = 1
            M[i][i] = -1
    return M


def matmul(A, B):
    n = len(A)
    Bt = list(zip(*B))
    return [[sum(a * b for a, b in zip(A[i], Bt[j])) for j in range(n)] for i in range(n)]


S1 = [0xE46A0359, 0x42F85949, 0xA4C63BBB, 0x49F250A9]


def signs(i):
    return -1 if (S1[i // 32] >> (i % 32)) % 2 == 1 else 1


def exp_field(h):
    return (h // 1024) % 32


def clamp1(h):
    return 0x7BFF if h % 32768 > 0x7BFF else h


def f16mag(h):
    e, m = exp_field(h), h % 1024
    return m if e == 0 else (1024 + m) * 2 ** (e - 1)


def rn32(q):
    """exact round-to-nearest-even of a Fraction to binary32 (normal range), as a Fraction"""
    if q == 0:
        return Fraction(0)
    s = -1 if q < 0 else 1
    a = abs(q)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    while Fraction(2) ** e > a:
        e -= 1
    while Fraction(2) ** (e + 1) <= a:
        e += 1
    quantum = Fraction(2) ** (e - 23)
    k = a / quantum
    fl = k.numerator // k.denominator
    rem = k - fl
    if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and fl % 2 == 1):
        fl += 1
    return s * fl * quantum


def main():
    ok_all = True

    def rep(ok, msg):
        nonlocal ok_all
        print(f"[{'PASS' if ok else 'FAIL'}] {msg}")
        ok_all &= ok

    H = sylvester()
    B = stage(0)
    for b in range(1, 7):
        B = matmul(stage(b), B)
    rep(B == H, "L1 decoderButterfly = stage 6 * ... * stage 0 == sylvester (all 16,384 entries)")
    HH = matmul(H, H)
    spec = importlib.util.spec_from_file_location("spec", os.path.join(ROOT, "python", "tqt", "spec.py"))
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    sign_ok = all(signs(i) == (-1 if (S.S1[i >> 5] >> (i & 31)) & 1 else 1) for i in range(128))
    rep(all(H[i][j] == H[j][i] for i in range(128) for j in range(128)) and all(HH[i][j] == (128 if i == j else 0) for i in range(128) for j in range(128))
        and sign_ok, "L2 sylvester_transpose, sylvester_mul_self (H H = 128 I); signs == the decoder's S1 (sign_neg)")
    rnd = random.Random(7)
    c = Fraction(S.C_F32)
    bad = 0
    for _ in range(25):
        r = [Fraction(rnd.randint(-2 ** 22, 2 ** 22), 2 ** rnd.randint(0, 24)) for _ in range(128)]
        x = [Fraction(rnd.randint(-2 ** 24, 2 ** 24), 2 ** rnd.randint(0, 30)) for _ in range(128)]
        plain = [c * signs(i) * sum(H[i][j] * r[j] for j in range(128)) for i in range(128)]
        xr = [c * sum(H[i][j] * signs(j) * x[j] for j in range(128)) for i in range(128)]
        bad += sum(p * xi for p, xi in zip(plain, x)) != sum(ri * v for ri, v in zip(r, xr))
    # the stage-built decoder == the reference spec's exact un-rotation (the matrix X1 of fused-r1 builds from the spec code)
    ex_ok = True
    for _ in range(10):
        kv = rnd.choice([4, 5, 6, 8])
        Bk = bytes(rnd.getrandbits(8) for _ in range(8 * kv))
        rr = [Fraction(v) for v in S.decode_block(Bk, 0x3C00, kv, "c2", rot=False)]
        got = [Fraction(v) for v in S.decode_block(Bk, 0x3C00, kv, "c2", rot=True)]
        ex = [c * signs(i) * sum(H[i][j] * rr[j] for j in range(128)) for i in range(128)]
        den = c * sum(abs(v) for v in rr)
        ex_ok &= all(abs(g - e) <= den * Fraction(1, 2 ** 20) for g, e in zip(got, ex))
    rep(bad == 0 and ex_ok, f"L3 decoder_duality exact on 25 random rational cases ({bad} mismatches); c * D * H (stage-built) == "
                            "the reference spec decoder up to its FP32 rounding")
    fin = all(exp_field(clamp1(h)) <= 30 for h in range(65536))
    ident = all(clamp1(h) == h for h in range(65536) if h % 32768 <= 0x7BFF)
    bound = max(f16mag(clamp1(h)) for h in range(65536))
    rep(fin and ident and bound <= 65504 * 2 ** 24, f"L4 clamp1_finite, clamp1_id_of_finite, clamp1_bound on all 65,536 patterns (max |s| = "
                                                    f"{bound / 2 ** 24} = 65504)")
    lt = 128 * Fraction("3.96484375") * 65504 < 2 ** 25
    worst = 0.0
    for _ in range(2000):
        Bd = 3.96484375 * 65504
        r = [rnd.choice([-1, 1]) * Bd * rnd.random() ** 0.1 for _ in range(128)]
        i = rnd.randrange(128)
        v = abs(signs(i) * sum(H[i][j] * r[j] for j in range(128)))
        worst = max(worst, v / (128 * Bd))
    rep(lt and worst <= 1.0, f"L5 decode_partial_sums_lt (128 * 3.96484375 * 65504 = {128 * 3.96484375 * 65504:,.0f} < 2^25); "
                             f"decode_entry_abs_le on 2,000 vectors (max ratio {worst:.3f} <= 1)")
    u = Fraction(1, 2 ** 24)
    okf = True
    for _ in range(2000):
        n = rnd.randint(1, 64)
        a = [Fraction(rn32(Fraction(rnd.uniform(-2, 2)).limit_denominator(1 << 40))) for _ in range(n)]
        b = [Fraction(rn32(Fraction(rnd.uniform(-2, 2)).limit_denominator(1 << 40))) for _ in range(n)]
        acc = Fraction(0)
        for k in range(n):
            acc = rn32(a[k] * b[k] + acc)
        exact = sum(a[k] * b[k] for k in range(n))
        okf &= abs(acc - exact) <= ((1 + u) ** n - 1) * sum(abs(a[k] * b[k]) for k in range(n))
    rep(okf, "L6 fmaChain_error holds on 2,000 random FMA chains (n <= 64) with exact binary32 RN rounding")
    # L7 audit
    # r2: the stale discharge plan is not shipped (0 sorry remain); an absent plan reads as empty
    plan_path = os.path.join(ROOT, "lean", "SORRY-DISCHARGE-PLAN.md")
    plan = open(plan_path, encoding="utf-8").read() if os.path.isfile(plan_path) else ""
    lines = []
    ok7 = True
    for path in ("lean/TqtDecodeSpec.lean", "lean/TqtFusedGemvSpec.lean"):
        src = open(os.path.join(ROOT, path), encoding="utf-8").read()   # r2: explicit UTF-8 (Windows default is cp1252)
        parts = re.split(r"\ntheorem\s+", src)
        thms, sorries, nd = [], [], []
        for p in parts[1:]:
            name = p.split()[0]
            body = re.split(r"\n(?:theorem|def|end|/-!)\s", p)[0]
            thms.append(name)
            if re.search(r"\bsorry\b", body):
                sorries.append(name)
            proof = body.split(":= by", 1)[1] if ":= by" in body else ""
            if re.search(r"^\s*native_decide\s*$", proof, re.M):
                nd.append(name)
        missing = [s for s in sorries if f"`{s}`" not in plan]
        ok7 &= not missing
        lines.append(f"{os.path.basename(path)}: {len(thms)} theorems, {len(sorries)} sorry, {len(thms) - len(sorries)} with a written "
                     f"(unchecked) proof, {len(nd)} via native_decide; planned: {len(sorries) - len(missing)}/{len(sorries)}"
                     + (f" MISSING {missing}" if missing else ""))
    rep(ok7, "L7 sorry audit: " + "; ".join(lines))
    return 0 if ok_all else 1


def test_lean_definitions_7_of_7():
    """pytest entry (r2): L1-L7 must all PASS."""
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
