/-
  TqtDecodeSpec.lean — TQT-c2 (tqt-c2-v1) decode: executable definitions + theorem statements.

  STATUS (discharge run, 2026-12-05): KERNEL-CHECKED, 0 errors, no open proof, Lean 4.36.0 (6-vCPU Linux build host).
  Every theorem statement and definition below is unchanged from formal-verify-r1; only proofs and proof helpers were
  added.  No `native_decide` and no `bv_decide`: the finite facts are checked by the kernel (`decide +kernel`, with the
  2^18 windows split into 16 chunks of 2^14), so every theorem depends only on propext / Quot.sound (and
  Classical.choice for scale_product_exact).  See axioms.log.  The historical notes below describe the original plan.
  verify_tqt_exhaustive.py transliterates the computable definitions of this file (its lean_* functions) and checks
  them against IEEE behaviour on all 262,144 windows, and checks the four numeric constants below against the
  certificate (claim L1).  That validates the DEFINITIONS' semantics, not this file's syntax and not any proof.

  Core Lean 4 only (no Mathlib): BitVec, Nat, Int, Fin, List.  API names follow Lean 4 releases of 2024–2025
  (BitVec.zeroExtend — `setWidth` in newer releases —, BitVec.rotateLeft, BitVec.extractLsb', Nat.log2); adjust if the
  toolchain differs.  Intended tactics: `bv_decide` (bit-blasting; bundled with Lean ≥ 4.12) for the pure bit-vector
  lemmas, `decide` / `native_decide` for the finite exhaustive statements.  native_decide trusts the compiler and the
  `Lean.ofReduceBool` axiom; say so in any write-up that relies on it.

  Check:  lake build   (in lean-tqt-discharge-r1/work; about 10 min, about 7.5 GB RAM)
-/

namespace TqtDecodeSpec

/-! ## The c2 code constants (tqLLM `tqt-c2-v1`, re-implemented, Apache-2.0 origin) -/

def HA : BitVec 32 := 0x9E3779B1
def HB : BitVec 32 := 0x7F4A7C15
def M1 : BitVec 32 := 0x2C1B3C6D
def A1 : BitVec 32 := 0x9E3779B9
def M2 : BitVec 32 := 0x297A2D39
def A2 : BitVec 32 := 0x7F4A7C15
def HMASK : BitVec 32 := 0x8FFF8FFF
def HXOR : BitVec 32 := 0x3B603B60

/-! ## Trellis window: tail-biting over the 64 code bytes of a 128-weight block -/

/-- The 18-bit window at stream byte `p`: bytes p, p+1, p+2 (indices mod 64, `Fin 64` addition), little-endian. -/
def window (B : Fin 64 → BitVec 8) (p : Fin 64) : BitVec 32 :=
  ((B p).zeroExtend 32 ||| ((B (p + 1)).zeroExtend 32 <<< 8) ||| ((B (p + 2)).zeroExtend 32 <<< 16)) &&& 0x3FFFF

/-- The c2 hash of a window: two 32-bit words, each holding two FP16 halves (low half = even weight). -/
def c2 (w : BitVec 32) : BitVec 32 × BitVec 32 :=
  let x := (w * HA + HB) <<< 14
  let y := x.rotateLeft 16
  let z := y * M1 + A1
  let z2 := z * M2 + A2
  ((z &&& HMASK) ^^^ HXOR, (z2 &&& HMASK) ^^^ HXOR)

/-! ## Exact FP16 arithmetic in integer units of 2^-24 (every finite FP16 is an integer number of these units) -/

def expField (h : BitVec 16) : Nat := (h.toNat >>> 10) % 32

def isFiniteF16 (h : BitVec 16) : Bool := expField h != 31

def isNaNF16 (h : BitVec 16) : Bool := expField h == 31 && h.toNat % 1024 != 0

/-- Exact value of a finite FP16 bit pattern in units of 2^-24. -/
def f16Units (h : BitVec 16) : Int :=
  let e := expField h
  let m := h.toNat % 1024
  let mag : Nat := if e = 0 then m else (1024 + m) * 2 ^ (e - 1)
  if h.toNat ≥ 32768 then -(mag : Int) else (mag : Int)

/-- Round `u / 2^k` to the nearest integer, ties to even (used with k ≥ 1). -/
def rneDiv (u k : Nat) : Nat :=
  let q := u / 2 ^ k
  let r := u % 2 ^ k
  let half := 2 ^ k / 2
  if r > half ∨ (r = half ∧ q % 2 = 1) then q + 1 else q

/-- |value| = `u` units of 2^-24 (exact) → FP16 magnitude bits (15-bit field), round to nearest even, 0x7C00 (Inf)
on overflow.  Below 2048 units (subnormals and the first binade) the quantum is one unit, so the value is exact. -/
def roundUnitsToF16 (u : Nat) : Nat :=
  if u < 2048 then u
  else
    let e0 := Nat.log2 u - 9
    let n0 := rneDiv u (e0 - 1)
    let e := if n0 = 2048 then e0 + 1 else e0
    let n := if n0 = 2048 then 1024 else n0
    if e > 30 then 0x7C00 else e * 1024 + (n - 1024)

/-- IEEE binary16 addition of two finite values, round to nearest even (one lane of PTX `add.rn.f16x2`).
An exact zero is +0 unless both operands are −0. -/
def f16AddRNE (a b : BitVec 16) : BitVec 16 :=
  let s := f16Units a + f16Units b
  if s = 0 then (if a.toNat ≥ 32768 ∧ b.toNat ≥ 32768 then 0x8000 else 0)
  else
    let mag := roundUnitsToF16 s.natAbs
    BitVec.ofNat 16 (if s < 0 then mag + 32768 else mag)

/-- The two FP16 weights decoded from a window. -/
def pairF16 (w : BitVec 32) : BitVec 16 × BitVec 16 :=
  let h := c2 w
  (f16AddRNE (h.1.extractLsb' 0 16) (h.2.extractLsb' 0 16),
   f16AddRNE (h.1.extractLsb' 16 16) (h.2.extractLsb' 16 16))

/-! ## Constants established by the certificate (CERTIFICATE.json claim W4; re-checked by claim L1) -/

/-- max |v| over all windows = 3.96484375 = 66519040 · 2^-24 -/
def MAXV_UNITS : Nat := 66519040
/-- min nonzero |v| = 2^-13 = 2048 · 2^-24 -/
def MINV_NZ_UNITS : Nat := 2048
/-- distinct FP16 codes among the 524,288 decoded values -/
def NUM_DISTINCT : Nat := 11955
/-- max |v| in units of 2^-13 (every decoded value is a multiple of 2^-13) -/
def MAXV_UNITS_2M13 : Nat := 32480

/-! ## Binary32 exactness of a product (scale safety) -/

/-- Trailing zero bits of `n` (fuel-bounded structural recursion; fuel ≥ bit length suffices). -/
def tz : Nat → Nat → Nat
  | 0, _ => 0
  | fuel + 1, n => if n ≠ 0 ∧ n % 2 = 0 then tz fuel (n / 2) + 1 else 0

/-- Significant bits of `n > 0`: bit length of its odd part. -/
def sigBits (n : Nat) : Nat := Nat.log2 (n / 2 ^ tz 128 n) + 1

/-- `n · 2^-48` (n ≥ 0) is exactly representable as a finite binary32: at most 24 significant bits and magnitude
below 2^128.  (Its lowest set bit is ≥ 2^-48 > 2^-149, so the subnormal limit never applies.) -/
def f32ExactUnits48 (n : Nat) : Bool :=
  n == 0 || (decide (sigBits n ≤ 24) && decide (Nat.log2 n < 176))

/-! ## Proof helpers: kernel-checked exhaustive range checks (binary splitting keeps the recursion depth at k) -/

/-- `allRange k a f` checks f on [a, a + 2^k). -/
def allRange : Nat → Nat → (Nat → Bool) → Bool
  | 0, a, f => f a
  | k + 1, a, f => allRange k a f && allRange k (a + 2 ^ k) f

theorem allRange_spec (f : Nat → Bool) :
    ∀ k a, allRange k a f = true → ∀ w, a ≤ w → w < a + 2 ^ k → f w = true
  | 0, a, h, w, h1, h2 => by
    have : w = a := by rw [Nat.pow_zero] at h2; omega
    subst this; exact h
  | k + 1, a, h, w, h1, h2 => by
    simp only [allRange, Bool.and_eq_true] at h
    rw [Nat.pow_succ] at h2
    by_cases hw : w < a + 2 ^ k
    · exact allRange_spec f k a h.1 w h1 hw
    · exact allRange_spec f k (a + 2 ^ k) h.2 w (by omega) (by omega)

/-- Every 16-bit y: the masked and xored half has exponent field 12..15 (65,536 cases, kernel). -/
theorem half_aux : allRange 16 0 (fun n =>
    decide (12 ≤ expField ((BitVec.ofNat 16 n &&& 0x8FFF#16) ^^^ 0x3B60#16) ∧
      expField ((BitVec.ofNat 16 n &&& 0x8FFF#16) ^^^ 0x3B60#16) ≤ 15)) = true := by
  decide +kernel

theorem half_of_aux (y : BitVec 16) :
    12 ≤ expField ((y &&& 0x8FFF#16) ^^^ 0x3B60#16) ∧ expField ((y &&& 0x8FFF#16) ^^^ 0x3B60#16) ≤ 15 := by
  have h := of_decide_eq_true (allRange_spec _ 16 0 half_aux y.toNat (Nat.zero_le _) y.isLt)
  simpa using h

/-! ## Theorems (statements unchanged; proofs added by lean-tqt-discharge-r1 — see the header) -/

/-- (bounds of the trellis window) A window is an 18-bit value.
Intended proof: `BitVec.toNat_and` with `Nat.and_le_right`, or `bv_decide`. -/
theorem window_lt (B : Fin 64 → BitVec 8) (p : Fin 64) : (window B p).toNat < 2 ^ 18 := by
  unfold window
  rw [BitVec.toNat_and]
  exact Nat.lt_of_le_of_lt Nat.and_le_right (by decide)

theorem low18_and (v : BitVec 32) : (v &&& 0x3FFFF).toNat = v.toNat % 2 ^ 18 := by
  rw [BitVec.toNat_and]
  exact Nat.and_two_pow_sub_one_eq_mod _ 18

theorem HA_toNat : HA.toNat = 2654435761 := rfl

theorem HB_toNat : HB.toNat = 2135587861 := rfl

/-- The first hash word, in naturals: only x mod 2^18 matters (x · 2^14 mod 2^32 keeps bits 0..17 of x). -/
theorem low18_nat (x : Nat) :
    (x * 2654435761 % 2 ^ 32 + 2135587861) % 2 ^ 32 * 2 ^ 14 % 2 ^ 32 =
      (x % 2 ^ 18 * 2654435761 % 2 ^ 32 + 2135587861) % 2 ^ 32 * 2 ^ 14 % 2 ^ 32 := by
  have key : ∀ a : Nat, a % 2 ^ 32 * 2 ^ 14 % 2 ^ 32 = a % 2 ^ 18 * 2 ^ 14 := by
    intro a; omega
  have h1 : ∀ a b : Nat, (a % 2 ^ 32 + b) % 2 ^ 18 = (a + b) % 2 ^ 18 := by
    intro a b; omega
  have h2 : (x * 2654435761 + 2135587861) % 2 ^ 18 = (x % 2 ^ 18 * 2654435761 + 2135587861) % 2 ^ 18 := by
    omega
  rw [key, key, h1, h1, h2]

/-- The first hash word only depends on the low 18 bits of the window. -/
theorem c2_x_low18 (v : BitVec 32) :
    (v * HA + HB) <<< 14 = ((v &&& 0x3FFFF) * HA + HB) <<< 14 := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_shiftLeft, BitVec.toNat_shiftLeft, BitVec.toNat_add, BitVec.toNat_add, BitVec.toNat_mul,
    BitVec.toNat_mul, low18_and, HA_toNat, HB_toNat, Nat.shiftLeft_eq, Nat.shiftLeft_eq]
  exact low18_nat v.toNat

/-- (W3) Only the low 18 bits of a 32-bit word reach the hash: (w·HA + HB) <<< 14 = w·(HA <<< 14) + (HB <<< 14) mod
2^32 and HA <<< 14 is a multiple of 2^14, so bits ≥ 18 of w are multiplied by a multiple of 2^32.
Intended proof: `bv_decide` on the first word x (the rest of c2 is a function of x).  Certificate: W3 (all 2^32). -/
theorem c2_low18 (v : BitVec 32) : c2 v = c2 (v &&& 0x3FFFF) := by
  unfold c2
  rw [c2_x_low18 v]


/-- (W2) Every hash half is a finite normal FP16 with exponent field 12..15, i.e. |h| ∈ [1/8, 2), for EVERY 32-bit z
(the mask clears exponent bits 12–14, the xor sets 12 and 13).  Intended proof: `bv_decide`.  Certificate: W2. -/
theorem half_exponent_lo (z : BitVec 32) :
    12 ≤ expField (((z &&& HMASK) ^^^ HXOR).extractLsb' 0 16) ∧
      expField (((z &&& HMASK) ^^^ HXOR).extractLsb' 0 16) ≤ 15 := by
  rw [BitVec.extractLsb'_xor, BitVec.extractLsb'_and]
  have hM : HMASK.extractLsb' 0 16 = 0x8FFF#16 := by decide
  have hX : HXOR.extractLsb' 0 16 = 0x3B60#16 := by decide
  rw [hM, hX]
  exact half_of_aux _

theorem half_exponent_hi (z : BitVec 32) :
    12 ≤ expField (((z &&& HMASK) ^^^ HXOR).extractLsb' 16 16) ∧
      expField (((z &&& HMASK) ^^^ HXOR).extractLsb' 16 16) ≤ 15 := by
  rw [BitVec.extractLsb'_xor, BitVec.extractLsb'_and]
  have hM : HMASK.extractLsb' 16 16 = 0x8FFF#16 := by decide
  have hX : HXOR.extractLsb' 16 16 = 0x3B60#16 := by decide
  rw [hM, hX]
  exact half_of_aux _

/-! ### Kernel check of all 2^18 windows (16 chunks of 2^14; no `native_decide`) -/

/-- Everything `pair_finite`, `pair_bounds` and `pair_multiple_2m13` state about one window. -/
def windowOK (w : Nat) : Bool :=
  let p := pairF16 (BitVec.ofNat 32 w)
  isFiniteF16 p.1 && isFiniteF16 p.2 &&
  decide ((f16Units p.1).natAbs ≤ MAXV_UNITS) && decide ((f16Units p.2).natAbs ≤ MAXV_UNITS) &&
  decide ((f16Units p.1).natAbs = 0 ∨ MINV_NZ_UNITS ≤ (f16Units p.1).natAbs) &&
  decide ((f16Units p.2).natAbs = 0 ∨ MINV_NZ_UNITS ≤ (f16Units p.2).natAbs) &&
  decide (f16Units p.1 % 2048 = 0) && decide (f16Units p.2 % 2048 = 0)

set_option maxHeartbeats 0 in
theorem windows_chunk0 : allRange 14 (0 * 2 ^ 14) windowOK = true := by decide +kernel
set_option maxHeartbeats 0 in
theorem windows_chunk1 : allRange 14 (1 * 2 ^ 14) windowOK = true := by decide +kernel
set_option maxHeartbeats 0 in
theorem windows_chunk2 : allRange 14 (2 * 2 ^ 14) windowOK = true := by decide +kernel
set_option maxHeartbeats 0 in
theorem windows_chunk3 : allRange 14 (3 * 2 ^ 14) windowOK = true := by decide +kernel
set_option maxHeartbeats 0 in
theorem windows_chunk4 : allRange 14 (4 * 2 ^ 14) windowOK = true := by decide +kernel
set_option maxHeartbeats 0 in
theorem windows_chunk5 : allRange 14 (5 * 2 ^ 14) windowOK = true := by decide +kernel
set_option maxHeartbeats 0 in
theorem windows_chunk6 : allRange 14 (6 * 2 ^ 14) windowOK = true := by decide +kernel
set_option maxHeartbeats 0 in
theorem windows_chunk7 : allRange 14 (7 * 2 ^ 14) windowOK = true := by decide +kernel
set_option maxHeartbeats 0 in
theorem windows_chunk8 : allRange 14 (8 * 2 ^ 14) windowOK = true := by decide +kernel
set_option maxHeartbeats 0 in
theorem windows_chunk9 : allRange 14 (9 * 2 ^ 14) windowOK = true := by decide +kernel
set_option maxHeartbeats 0 in
theorem windows_chunk10 : allRange 14 (10 * 2 ^ 14) windowOK = true := by decide +kernel
set_option maxHeartbeats 0 in
theorem windows_chunk11 : allRange 14 (11 * 2 ^ 14) windowOK = true := by decide +kernel
set_option maxHeartbeats 0 in
theorem windows_chunk12 : allRange 14 (12 * 2 ^ 14) windowOK = true := by decide +kernel
set_option maxHeartbeats 0 in
theorem windows_chunk13 : allRange 14 (13 * 2 ^ 14) windowOK = true := by decide +kernel
set_option maxHeartbeats 0 in
theorem windows_chunk14 : allRange 14 (14 * 2 ^ 14) windowOK = true := by decide +kernel
set_option maxHeartbeats 0 in
theorem windows_chunk15 : allRange 14 (15 * 2 ^ 14) windowOK = true := by decide +kernel

theorem windows_chunks : ∀ c, c < 16 → allRange 14 (c * 2 ^ 14) windowOK = true
  | 0, _ => windows_chunk0
  | 1, _ => windows_chunk1
  | 2, _ => windows_chunk2
  | 3, _ => windows_chunk3
  | 4, _ => windows_chunk4
  | 5, _ => windows_chunk5
  | 6, _ => windows_chunk6
  | 7, _ => windows_chunk7
  | 8, _ => windows_chunk8
  | 9, _ => windows_chunk9
  | 10, _ => windows_chunk10
  | 11, _ => windows_chunk11
  | 12, _ => windows_chunk12
  | 13, _ => windows_chunk13
  | 14, _ => windows_chunk14
  | 15, _ => windows_chunk15
  | _ + 16, h => absurd h (by omega)

theorem windowOK_all (w : Fin (2 ^ 18)) : windowOK w.val = true := by
  have hw := w.isLt
  have hc : w.val / 2 ^ 14 < 16 := by omega
  exact allRange_spec _ 14 _ (windows_chunks _ hc) w.val (Nat.div_mul_le_self _ _)
    (by have := Nat.lt_div_mul_add (a := w.val) (b := 2 ^ 14) (by decide); omega)

theorem windowOK_spec (w : Fin (2 ^ 18)) :
    let p := pairF16 (BitVec.ofNat 32 w.val)
    (isFiniteF16 p.1 = true ∧ isFiniteF16 p.2 = true) ∧
    ((f16Units p.1).natAbs ≤ MAXV_UNITS ∧ (f16Units p.2).natAbs ≤ MAXV_UNITS ∧
      ((f16Units p.1).natAbs = 0 ∨ MINV_NZ_UNITS ≤ (f16Units p.1).natAbs) ∧
      ((f16Units p.2).natAbs = 0 ∨ MINV_NZ_UNITS ≤ (f16Units p.2).natAbs)) ∧
    (f16Units p.1 % 2048 = 0 ∧ f16Units p.2 % 2048 = 0) := by
  have h := windowOK_all w
  simp only [windowOK, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨a1, a2⟩, b1⟩, b2⟩, b3⟩, b4⟩, c1⟩, c2⟩ := h
  exact ⟨⟨a1, a2⟩, ⟨b1, b2, b3, b4⟩, ⟨c1, c2⟩⟩

/-- (W4) Every window decodes to two finite FP16 values (no Inf, no NaN).
Intended proof: `native_decide` over 2^18 windows (or: from half_exponent_* the sum of two halves has |·| < 4).
Certificate: W1 + W4. -/
theorem pair_finite : ∀ w : Fin (2 ^ 18),
    isFiniteF16 (pairF16 (BitVec.ofNat 32 w.val)).1 = true ∧ isFiniteF16 (pairF16 (BitVec.ofNat 32 w.val)).2 = true := by
  intro w
  exact (windowOK_spec w).1

/-- (W4) Exact magnitude bounds: |v| ≤ MAXV_UNITS · 2^-24 and every nonzero |v| ≥ 2^-13 (so no FP16 subnormal).
Intended proof: `native_decide`.  Certificate: W4. -/
theorem pair_bounds : ∀ w : Fin (2 ^ 18),
    (f16Units (pairF16 (BitVec.ofNat 32 w.val)).1).natAbs ≤ MAXV_UNITS ∧
      (f16Units (pairF16 (BitVec.ofNat 32 w.val)).2).natAbs ≤ MAXV_UNITS ∧
      ((f16Units (pairF16 (BitVec.ofNat 32 w.val)).1).natAbs = 0 ∨
        MINV_NZ_UNITS ≤ (f16Units (pairF16 (BitVec.ofNat 32 w.val)).1).natAbs) ∧
      ((f16Units (pairF16 (BitVec.ofNat 32 w.val)).2).natAbs = 0 ∨
        MINV_NZ_UNITS ≤ (f16Units (pairF16 (BitVec.ofNat 32 w.val)).2).natAbs) := by
  intro w
  exact (windowOK_spec w).2.1

/-- (W4, used by U5) Every decoded value is a multiple of 2^-13 = 2^11 units.  Intended proof: `native_decide`, or
from half_exponent_*: both halves are multiples of 2^-13 and FP16 rounding of such a sum stays on that grid. -/
theorem pair_multiple_2m13 : ∀ w : Fin (2 ^ 18),
    (f16Units (pairF16 (BitVec.ofNat 32 w.val)).1) % 2048 = 0 ∧
      (f16Units (pairF16 (BitVec.ofNat 32 w.val)).2) % 2048 = 0 := by
  intro w
  exact (windowOK_spec w).2.2

/-- (S1) The FP16 scale domain: 63,488 finite codes (2 zeros, 2,046 subnormals, 61,440 normals); 2 infinities and
2,046 NaNs are the non-finite rest.  Intended proof: `decide` / `native_decide`.  Certificate: S1. -/
theorem scale_finite_count :
    ((List.range 65536).filter (fun h => isFiniteF16 (BitVec.ofNat 16 h))).length = 63488 := by
  decide +kernel

theorem scale_nan_count :
    ((List.range 65536).filter (fun h => isNaNF16 (BitVec.ofNat 16 h))).length = 2046 := by
  decide +kernel

/-! ### Helpers for `scale_product_exact`: every FP16 magnitude is m · 2^k with m < 2^11 -/

theorem f16Units_natAbs (h : BitVec 16) :
    ∃ m k, m < 2048 ∧ k ≤ 30 ∧ (f16Units h).natAbs = m * 2 ^ k := by
  have he : expField h < 32 := Nat.mod_lt _ (by decide)
  have hm : h.toNat % 1024 < 1024 := Nat.mod_lt _ (by decide)
  have habs : (f16Units h).natAbs =
      (if expField h = 0 then h.toNat % 1024 else (1024 + h.toNat % 1024) * 2 ^ (expField h - 1)) := by
    unfold f16Units
    dsimp only
    split <;> simp
  rw [habs]
  split
  · exact ⟨h.toNat % 1024, 0, by omega, by omega, by simp⟩
  · exact ⟨1024 + h.toNat % 1024, expField h - 1, by omega, by omega, rfl⟩

/-- `tz` counts at least the k trailing zeros of m · 2^k (m > 0), given enough fuel. -/
theorem tz_ge (m : Nat) (hm : 0 < m) : ∀ k fuel, k ≤ fuel → k ≤ tz fuel (m * 2 ^ k) := by
  intro k
  induction k with
  | zero => intro _ _; exact Nat.zero_le _
  | succ k ih =>
    intro fuel hf
    cases fuel with
    | zero => omega
    | succ fuel =>
      have hp := Nat.two_pow_pos k
      have hsplit : m * 2 ^ (k + 1) = m * 2 ^ k * 2 := by rw [Nat.pow_succ, Nat.mul_assoc]
      have hpos : m * 2 ^ (k + 1) ≠ 0 := by
        rw [hsplit]; exact Nat.mul_ne_zero (Nat.mul_ne_zero (by omega) (by omega)) (by decide)
      have heven : m * 2 ^ (k + 1) % 2 = 0 := by rw [hsplit]; exact Nat.mul_mod_left _ _
      have hdiv : m * 2 ^ (k + 1) / 2 = m * 2 ^ k := by rw [hsplit]; exact Nat.mul_div_cancel _ (by decide)
      rw [tz]
      split
      · rw [hdiv]
        have := ih fuel (by omega)
        omega
      · rename_i hn
        exact absurd ⟨hpos, heven⟩ hn

/-- m · 2^k with m < 2^24 has at most 24 significant bits. -/
theorem sigBits_mul_pow_le (m k : Nat) (hm : m < 2 ^ 24) (hk : k ≤ 128) : sigBits (m * 2 ^ k) ≤ 24 := by
  unfold sigBits
  rcases Nat.eq_zero_or_pos m with h0 | hpos
  · subst h0; simp
  · have ht := tz_ge m hpos k 128 hk
    have hle : m * 2 ^ k / 2 ^ tz 128 (m * 2 ^ k) ≤ m := by
      calc m * 2 ^ k / 2 ^ tz 128 (m * 2 ^ k) ≤ m * 2 ^ k / 2 ^ k :=
            Nat.div_le_div_left (Nat.pow_le_pow_right (by decide) ht) (Nat.two_pow_pos _)
        _ = m := Nat.mul_div_cancel _ (Nat.two_pow_pos _)
    generalize m * 2 ^ k / 2 ^ tz 128 (m * 2 ^ k) = x at hle
    rcases Nat.eq_zero_or_pos x with hx | hx
    · subst hx; simp
    · have := (Nat.log2_lt (Nat.pos_iff_ne_zero.mp hx)).mpr (Nat.lt_of_le_of_lt hle hm)
      omega

/-- The product of ANY two FP16 values (finite or not, as `f16Units` reads them) is exact in binary32 units. -/
theorem f16_product_exact (h1 h2 : BitVec 16) :
    f32ExactUnits48 ((f16Units h1 * f16Units h2).natAbs) = true := by
  obtain ⟨m1, k1, hm1, hk1, e1⟩ := f16Units_natAbs h1
  obtain ⟨m2, k2, hm2, hk2, e2⟩ := f16Units_natAbs h2
  rw [Int.natAbs_mul, e1, e2]
  have hprod : m1 * 2 ^ k1 * (m2 * 2 ^ k2) = (m1 * m2) * 2 ^ (k1 + k2) := by
    rw [Nat.pow_add, Nat.mul_assoc, Nat.mul_assoc, Nat.mul_left_comm (2 ^ k1)]
  rw [hprod]
  have hmm : m1 * m2 < 2 ^ 24 := by
    have := Nat.mul_le_mul (show m1 ≤ 2047 by omega) (show m2 ≤ 2047 by omega)
    omega
  unfold f32ExactUnits48
  rcases Nat.eq_zero_or_pos (m1 * m2 * 2 ^ (k1 + k2)) with hz | hz
  · simp [hz]
  · have hs := sigBits_mul_pow_le (m1 * m2) (k1 + k2) hmm (by omega)
    have hl : Nat.log2 (m1 * m2 * 2 ^ (k1 + k2)) < 176 := by
      apply (Nat.log2_lt (by omega)).mpr
      calc m1 * m2 * 2 ^ (k1 + k2) < 2 ^ 24 * 2 ^ (k1 + k2) :=
            Nat.mul_lt_mul_of_pos_right hmm (Nat.two_pow_pos _)
        _ = 2 ^ (24 + (k1 + k2)) := (Nat.pow_add _ _ _).symm
        _ ≤ 2 ^ 176 := Nat.pow_le_pow_right (by decide) (by omega)
    simp [hs, hl]

/-- (S2) FP16 scale safety: for every finite scale code s and every window, v · s is an exact, finite binary32
value (v ≤ 15 significant bits... in fact ≤ 11; s ≤ 11; product ≤ 22 ≤ 24; |v·s| < 4 · 65504 < 2^128).
Intended proof: the bit-width argument above, or `native_decide` over 63,488 × 2^18.
Certificate: S2 (structural proof per scale code + C++ brute force over all 7.6e8 (scale, distinct value) products). -/
theorem scale_product_exact : ∀ (s : Fin 65536) (w : Fin (2 ^ 18)),
    isFiniteF16 (BitVec.ofNat 16 s.val) = true →
      f32ExactUnits48 ((f16Units (pairF16 (BitVec.ofNat 32 w.val)).1 * f16Units (BitVec.ofNat 16 s.val)).natAbs) = true ∧
      f32ExactUnits48 ((f16Units (pairF16 (BitVec.ofNat 32 w.val)).2 * f16Units (BitVec.ofNat 16 s.val)).natAbs) = true := by
  intro s w _
  exact ⟨f16_product_exact _ _, f16_product_exact _ _⟩

/-- (U5, numeric core) With every |v| ≤ MAXV_UNITS_2M13 · 2^-13, a scale whose odd mantissa part is at most 3 keeps
every partial sum of the 128-point butterfly below 2^24 quanta, so all 7 stages are exact in binary32.
Intended proof: `decide` (closed numeric fact; 128 · 32480 · 3 = 12,472,320 < 16,777,216).  Certificate: U5. -/
theorem butterfly_exact_margin : 128 * MAXV_UNITS_2M13 * 3 < 2 ^ 24 := by
  decide

end TqtDecodeSpec
