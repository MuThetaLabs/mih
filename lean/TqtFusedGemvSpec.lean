/-
  TqtFusedGemvSpec.lean — formal specification of the Hadamard-dual fused TQT-c2 GEMV
  (the fused-GEMV study and its Lean follow-up), with the TQT-CLAMP-1 finiteness facts and the decode magnitude bound.

  STATUS (lean-tqt-discharge-r1, 2026-12-05): KERNEL-CHECKED, 0 errors, no open proof, Lean 4.36.0 + Mathlib v4.36.0.
  Every theorem statement and definition below is unchanged; the import of the removed module
  Mathlib.LinearAlgebra.Matrix.Transpose became Mathlib.Data.Matrix.Diagonal.  No `native_decide`: the two finite
  matrix facts are reduced to kernel-checked entry recursions (`decide +kernel`).  Axioms: propext, Quot.sound and
  Classical.choice only (axioms.log).  The historical notes below describe the original plan.
  (Original status: no Lean toolchain on the authoring host; zero installs there.)
  The proofs below are written against Mathlib (2025 API: `Matrix`, `⬝ᵥ`, `*ᵥ`, `ᵥ*`, `Matrix.mulVec_transpose`,
  `Matrix.dotProduct_mulVec`, `Matrix.transpose_mul`, `Matrix.diagonal_transpose`); lemma names drift between Mathlib
  revisions — SORRY-DISCHARGE-PLAN.md lists the fallbacks.  Proofs that were not attempted were left open and planned
  there.  tests/test_lean_defs.py transliterates every computable definition of this file and checks every decidable
  statement exhaustively (and the duality exactly on random integer vectors): that validates the STATEMENTS, not
  this file's syntax and not any proof.

  What is specified (matching the TensorLean-clean PTX of src/tqt_fgemv2.cu and vendor/fused-r1):
    §1  the duality  ⟨(c • (D * H)) *ᵥ r, x⟩ = ⟨r, (c • (H * D)) *ᵥ x⟩  for any symmetric H and diagonal D
        (the fused kernel computes the right-hand side: r = code * s per 128-block, x_rot = c · H · D · x)
    §2  the decoder's un-rotation IS c · D · H with H the 128-point Sylvester Hadamard matrix: H = B₆ ⋯ B₀ (its 7
        butterfly stages, bit 0 and 1 in-lane, bits 2..6 across lanes), H = Hᵀ, H * H = 128 • 1; D = S1 signs
    §3  TQT-CLAMP-1: every clamped FP16 scale is finite (exponent field ≤ 30) and |s| ≤ 65504
    §4  decode magnitude: with |code| ≤ 3.96484375 and |s| ≤ 65504, every partial sum of the un-rotation is below
        2^25 in magnitude (no overflow in the FP32 butterflies; the decoded weights are finite)
    §5  the fused FMA path's floating-point error bound (statement; proof planned)
-/
import Mathlib.Data.Matrix.Basic
import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Matrix.Diagonal
import Mathlib.Tactic

open Matrix

namespace TqtFusedGemvSpec

/-! ## §1 The duality (any commutative ring, any finite index type) -/

section Duality

variable {n : Type*} [Fintype n] [DecidableEq n] {R : Type*} [CommRing R]

/-- ⟨A r, x⟩ = ⟨r, Aᵀ x⟩.  Proof: x ⬝ᵥ (A *ᵥ r) = (x ᵥ* A) ⬝ᵥ r = (Aᵀ *ᵥ x) ⬝ᵥ r. -/
theorem dot_mulVec_eq_dot_transpose_mulVec (A : Matrix n n R) (r x : n → R) :
    (A *ᵥ r) ⬝ᵥ x = r ⬝ᵥ (Aᵀ *ᵥ x) := by
  rw [dotProduct_comm, dotProduct_mulVec, mulVec_transpose, dotProduct_comm]

/-- THE FUSED-GEMV DUALITY.  For a symmetric H, a diagonal D = diagonal d and a scalar c:
    ⟨c (D H) r, x⟩ = ⟨r, c (H D) x⟩  — the decoder's plain weights dotted with x equal the rotated-basis values r
    (= code · s, exact in FP32) dotted with the ONCE-rotated input x_rot = c · H · D · x.  Note the order on the
    right: signs first, then H. -/
theorem fused_duality (H : Matrix n n R) (hH : Hᵀ = H) (d : n → R) (c : R) (r x : n → R) :
    ((c • (diagonal d * H)) *ᵥ r) ⬝ᵥ x = r ⬝ᵥ ((c • (H * diagonal d)) *ᵥ x) := by
  rw [dot_mulVec_eq_dot_transpose_mulVec, transpose_smul, transpose_mul, hH, diagonal_transpose]

/-- A GEMV row is a sum of 128-blocks; the duality holds block by block, hence for the row. -/
theorem fused_duality_row {ι : Type*} (blocks : Finset ι) (H : Matrix n n R) (hH : Hᵀ = H) (d : n → R) (c : R)
    (r x : ι → n → R) :
    ∑ b ∈ blocks, ((c • (diagonal d * H)) *ᵥ r b) ⬝ᵥ x b = ∑ b ∈ blocks, r b ⬝ᵥ ((c • (H * diagonal d)) *ᵥ x b) := by
  refine Finset.sum_congr rfl (fun b _ => ?_)
  exact fused_duality H hH d c (r b) (x b)

end Duality

/-! ## §2 The decoder's matrices: Sylvester H as 7 butterfly stages, the S1 signs -/

/-- Number of set bits (structural on n / 2). -/
def popc (n : ℕ) : ℕ :=
  if h : n = 0 then 0 else n % 2 + popc (n / 2)
termination_by n
decreasing_by omega

/-- The 128-point Sylvester Hadamard matrix: H i j = (-1)^popcount(i AND j). -/
def sylvester : Matrix (Fin 128) (Fin 128) ℤ :=
  fun i j => if popc (i.val &&& j.val) % 2 = 0 then 1 else -1

/-- Butterfly stage on index bit b (the decoder's in-lane stages are b = 0, 1; its five shuffle stages b = 2..6):
    out[i] = v[i] + v[i xor 2^b] if bit b of i is 0, v[i xor 2^b] − v[i] otherwise
    (tqt_sub4_core.hpp inlane / xstage; unrot128 of tqt_ref.hpp). -/
def stage (b : ℕ) : Matrix (Fin 128) (Fin 128) ℤ :=
  fun i j =>
    if (i.val >>> b) % 2 = 0 then (if j.val = i.val ∨ j.val = (i.val ^^^ 2 ^ b) then 1 else 0)
    else (if j.val = (i.val ^^^ 2 ^ b) then 1 else if j.val = i.val then -1 else 0)

/-- The decoder applies the stages in the order b = 0, 1, …, 6. -/
def decoderButterfly : Matrix (Fin 128) (Fin 128) ℤ :=
  stage 6 * stage 5 * stage 4 * stage 3 * stage 2 * stage 1 * stage 0

/-! Proof helpers: a stage touches two rows only, so the 7-fold product has a 2^7-term recursion per entry
(the plain product would cost 128^6 terms per entry). -/

/-- The butterfly partner of row i at bit b (the `% 128` is a no-op for b < 7). -/
def partner (b : ℕ) (i : Fin 128) : Fin 128 := ⟨(i.val ^^^ 2 ^ b) % 128, Nat.mod_lt _ (by decide)⟩

theorem partner_val (b : ℕ) (hb : b < 7) (i : Fin 128) : (partner b i).val = i.val ^^^ 2 ^ b := by
  unfold partner
  apply Nat.mod_eq_of_lt
  have h1 : i.val < 2 ^ 7 := i.isLt
  have h2 : 2 ^ b < 2 ^ 7 := Nat.pow_lt_pow_right (by decide) hb
  exact Nat.xor_lt_two_pow h1 h2

theorem partner_ne (b : ℕ) (i : Fin 128) : i.val ≠ i.val ^^^ 2 ^ b := by
  intro h
  have h2 : i.val ^^^ (i.val ^^^ 2 ^ b) = 0 := by rw [← h, Nat.xor_self]
  rw [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor] at h2
  exact absurd h2 (Nat.pos_iff_ne_zero.mp (Nat.two_pow_pos b))

theorem stage_mul_apply (b : ℕ) (hb : b < 7) (M : Matrix (Fin 128) (Fin 128) ℤ) (i j : Fin 128) :
    (stage b * M) i j =
      if (i.val >>> b) % 2 = 0 then M i j + M (partner b i) j else M (partner b i) j - M i j := by
  have hp := partner_val b hb i
  have hn := partner_ne b i
  have hne : i ≠ partner b i := fun h => hn (by rw [← hp, ← h])
  rw [Matrix.mul_apply, Fintype.sum_eq_add i (partner b i) hne]
  · simp only [stage, hp, true_or, or_true, ↓reduceIte, hn, Ne.symm hn]
    split_ifs <;> ring
  · intro k ⟨hki, hkp⟩
    have h1 : k.val ≠ i.val := fun h => hki (Fin.ext h)
    have h2 : k.val ≠ i.val ^^^ 2 ^ b := fun h => hkp (Fin.ext (by rw [hp, h]))
    simp [stage, h1, h2]

/-- The stages multiplied right-associated: prodStages b = stage b * (stage (b-1) * ... * stage 0). -/
def prodStages : ℕ → Matrix (Fin 128) (Fin 128) ℤ
  | 0 => stage 0
  | b + 1 => stage (b + 1) * prodStages b

/-- Entry recursion of prodStages (2^b terms per entry). -/
def bfly : ℕ → Fin 128 → Fin 128 → ℤ
  | 0, i, j => stage 0 i j
  | b + 1, i, j =>
    if (i.val >>> (b + 1)) % 2 = 0 then bfly b i j + bfly b (partner (b + 1) i) j
    else bfly b (partner (b + 1) i) j - bfly b i j

theorem prodStages_apply : ∀ b, b < 7 → ∀ i j, prodStages b i j = bfly b i j
  | 0, _, _, _ => rfl
  | b + 1, hb, i, j => by
    rw [prodStages, stage_mul_apply (b + 1) hb, prodStages_apply b (by omega),
      prodStages_apply b (by omega), bfly]

/-- `popc` with fuel (structural recursion, so the kernel can evaluate it). -/
def popcF : ℕ → ℕ → ℕ
  | 0, _ => 0
  | f + 1, n => if n = 0 then 0 else n % 2 + popcF f (n / 2)

theorem popc_eq_popcF : ∀ f n, n < 2 ^ f → popc n = popcF f n
  | 0, n, h => by
    have : n = 0 := by simp at h; omega
    subst this; rw [popc]; rfl
  | f + 1, n, h => by
    rw [popc, popcF]
    by_cases hn : n = 0
    · simp [hn]
    · simp only [hn, ↓reduceDIte, ↓reduceIte]
      rw [popc_eq_popcF f (n / 2) (by rw [Nat.pow_succ] at h; omega)]

/-- (-1)^popcount(a AND b) on naturals, kernel-computable. -/
def sylF (a b : ℕ) : ℤ := if popcF 7 (a &&& b) % 2 = 0 then 1 else -1

theorem sylvester_eq_sylF (i j : Fin 128) : sylvester i j = sylF i.val j.val := by
  simp only [sylvester, sylF, popc_eq_popcF 7 _ (Nat.and_lt_two_pow i.val j.isLt)]

set_option maxHeartbeats 0 in
/-- The 16,384 entries of the 2^7-term recursion against (-1)^popcount(i AND j) (finite, closed; kernel). -/
theorem bfly_eq_sylF : ∀ i j : Fin 128, bfly 6 i j = sylF i.val j.val := by
  decide +kernel

/-- A structurally recursive sum, kernel-computable. -/
def sumTo : ℕ → (ℕ → ℤ) → ℤ
  | 0, _ => 0
  | n + 1, f => sumTo n f + f n

theorem sum_range_eq_sumTo (f : ℕ → ℤ) : ∀ n, ∑ k ∈ Finset.range n, f k = sumTo n f
  | 0 => by simp [sumTo]
  | n + 1 => by rw [Finset.sum_range_succ, sum_range_eq_sumTo f n, sumTo]

set_option maxHeartbeats 0 in
/-- Row-column products of the Sylvester entries (16,384 sums of 128 terms; kernel). -/
theorem sylF_orth : ∀ i j : Fin 128,
    sumTo 128 (fun k => sylF i.val k * sylF k j.val) = if i = j then 128 else 0 := by
  decide +kernel

theorem decoderButterfly_eq_prodStages : decoderButterfly = prodStages 6 := by
  unfold decoderButterfly
  simp only [Matrix.mul_assoc]
  rfl

/-- The decoder's butterfly is exactly the Sylvester matrix (closed, finite: 128 × 128 integer entries).
    Proof: kernel evaluation.  `native_decide` trusts the compiler (`Lean.ofReduceBool`); `decide` is the
    trust-minimal alternative if it terminates in reasonable time. -/
theorem decoderButterfly_eq_sylvester : decoderButterfly = sylvester := by
  rw [decoderButterfly_eq_prodStages]
  ext i j
  rw [prodStages_apply 6 (by decide), bfly_eq_sylF, sylvester_eq_sylF]

/-- H is symmetric: popcount(i AND j) = popcount(j AND i). -/
theorem sylvester_transpose : sylvesterᵀ = sylvester := by
  ext i j
  simp only [transpose_apply, sylvester, Nat.and_comm]

/-- H H = 128 I (orthogonality; not needed for the duality, needed for encode → decode round trip). -/
theorem sylvester_mul_self : sylvester * sylvester = (128 : ℤ) • (1 : Matrix (Fin 128) (Fin 128) ℤ) := by
  ext i j
  rw [Matrix.mul_apply, Matrix.smul_apply, Matrix.one_apply]
  simp only [sylvester_eq_sylF]
  rw [show (∑ k : Fin 128, sylF i.val k.val * sylF k.val j.val) =
      ∑ k ∈ Finset.range 128, sylF i.val k * sylF k j.val from
      Fin.sum_univ_eq_sum_range (fun k => sylF i.val k * sylF k j.val) 128,
    sum_range_eq_sumTo, sylF_orth i j]
  split_ifs <;> simp

/-- The four S1 sign words of TQT-c2 (bit i of word i / 32 set = element i negated). -/
def S1 : Fin 4 → ℕ := ![0xE46A0359, 0x42F85949, 0xA4C63BBB, 0x49F250A9]

def signs (i : Fin 128) : ℤ :=
  if (S1 ⟨i.val / 32, by have := i.isLt; omega⟩ >>> (i.val % 32)) % 2 = 1 then -1 else 1

/-- The decoder (exact arithmetic) computes plain = c · D · H · r with D = diagonal signs, over any commutative ring
    receiving ℤ (in particular ℝ), so the fused kernel's x_rot = c · H · D · x is the exact dual (§1). -/
theorem decoder_duality {R : Type*} [CommRing R] (c : R) (r x : Fin 128 → R) :
    ((c • (diagonal (fun i => (signs i : R)) * sylvester.map (Int.cast : ℤ → R))) *ᵥ r) ⬝ᵥ x =
      r ⬝ᵥ ((c • (sylvester.map (Int.cast : ℤ → R) * diagonal (fun i => (signs i : R)))) *ᵥ x) := by
  apply fused_duality
  rw [← transpose_map, sylvester_transpose]

/-! ## §3 TQT-CLAMP-1: finite FP16 scales -/

/-- FP16 exponent field of a 16-bit pattern (given as a natural number < 2^16). -/
def expField (h : ℕ) : ℕ := (h / 1024) % 32

/-- TQT-CLAMP-1 (encoder): a scale whose magnitude bits exceed 0x7BFF (Inf / NaN / ≥ 65520 after RNE) becomes 0x7BFF. -/
def clamp1 (h : ℕ) : ℕ := if h % 32768 > 0x7BFF then 0x7BFF else h

/-- Every clamped scale is finite: exponent field ≤ 30 (31 = Inf / NaN). -/
theorem clamp1_finite (h : ℕ) (hh : h < 65536) : expField (clamp1 h) ≤ 30 := by
  unfold clamp1 expField
  split_ifs <;> omega

/-- Magnitude of a finite FP16 pattern in units of 2^-24 (exact). -/
def f16Mag (h : ℕ) : ℕ :=
  let e := expField h
  let m := h % 1024
  if e = 0 then m else (1024 + m) * 2 ^ (e - 1)

/-- Every clamped scale has |s| ≤ 65504 (= 65504 · 2^24 units).  Finite: all 65,536 patterns. -/
theorem clamp1_bound : ∀ h : Fin 65536, f16Mag (clamp1 h.val) ≤ 65504 * 2 ^ 24 := by
  intro h
  have hf := clamp1_finite h.val h.isLt
  unfold f16Mag
  generalize clamp1 h.val = c at hf ⊢
  have hm : c % 1024 < 1024 := Nat.mod_lt _ (by decide)
  dsimp only
  split
  · omega
  · calc (1024 + c % 1024) * 2 ^ (expField c - 1) ≤ 2047 * 2 ^ 29 :=
          Nat.mul_le_mul (by omega) (Nat.pow_le_pow_right (by decide) (by omega))
      _ = 65504 * 2 ^ 24 := by norm_num

/-- The clamp is the identity on the finite range, so it never changes a scale that was already representable. -/
theorem clamp1_id_of_finite (h : ℕ) (hf : h % 32768 ≤ 0x7BFF) : clamp1 h = h := by
  unfold clamp1
  split_ifs <;> omega

/-! ## §4 Decode magnitude: no overflow in the FP32 un-rotation -/

/-- max |code| = 3.96484375 = 66519040 · 2^-24 (formal-verify certificate W4 for KV 8; the sub-4
    rates have the same maximum, 2.5-bpw study test T2), max |s| = 65504 (§3). -/
def MAXCODE : ℚ := 3.96484375
def MAXSCALE : ℚ := 65504

/-- Every partial sum of the 7-stage un-rotation of 128 values bounded by MAXCODE · MAXSCALE stays below 2^25
    (FP32 max ≈ 3.4 · 10^38): the decoded weights are finite for every code and every clamped scale.
    (128 · 3.96484375 · 65504 = 33,243,280 < 33,554,432.) -/
theorem decode_partial_sums_lt : 128 * MAXCODE * MAXSCALE < 2 ^ 25 := by
  norm_num [MAXCODE, MAXSCALE]

/-- The magnitude bound itself: if every |r_j| ≤ B then every entry of D H r is at most 128 B in magnitude
    (|D_i H_ij| = 1).  Intended proof: `Finset.abs_sum_le_sum_abs`, `abs_mul`, |±1| = 1, `Finset.sum_le_card_nsmul`. -/
theorem decode_entry_abs_le (r : Fin 128 → ℝ) (B : ℝ) (hr : ∀ j, |r j| ≤ B) (i : Fin 128) :
    |((diagonal (fun k => (signs k : ℝ)) * sylvester.map (Int.cast : ℤ → ℝ)) *ᵥ r) i| ≤ 128 * B := by
  have hs : ∀ k, |(signs k : ℝ)| = 1 := by
    intro k; unfold signs; split_ifs <;> simp
  have hh : ∀ k l, |((sylvester k l : ℤ) : ℝ)| = 1 := by
    intro k l; unfold sylvester; split_ifs <;> simp
  simp only [mulVec, dotProduct, diagonal_mul, map_apply]
  calc |∑ j, (signs i : ℝ) * ((sylvester i j : ℤ) : ℝ) * r j|
      ≤ ∑ j, |(signs i : ℝ) * ((sylvester i j : ℤ) : ℝ) * r j| := Finset.abs_sum_le_sum_abs _ _
    _ = ∑ j, |r j| := by
        refine Finset.sum_congr rfl (fun j _ => ?_)
        rw [abs_mul, abs_mul, hs, hh, one_mul, one_mul]
    _ ≤ ∑ _j : Fin 128, B := Finset.sum_le_sum (fun j _ => hr j)
    _ = 128 * B := by simp

/-! ## §5 Floating-point error bound of the fused FMA path (statement) -/

/-- A rounding operation with unit roundoff u (binary32: u = 2^-24): every result is the exact value times (1 + δ),
    |δ| ≤ u (no underflow / overflow: §3–§4 keep the decode finite; activations are assumed finite). -/
def RoundsWithin (u : ℝ) (fl : ℝ → ℝ) : Prop := ∀ y : ℝ, ∃ δ : ℝ, |δ| ≤ u ∧ fl y = y * (1 + δ)

/-- A chain of n fused multiply-adds acc ← fl(a_k · b_k + acc) (one rounding each, as FFMA). -/
def fmaChain (fl : ℝ → ℝ) (a b : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | k + 1 => fl (a k * b k + fmaChain fl a b k)

/-- The classical bound |fl-chain − exact| ≤ ((1 + u)^n − 1) Σ |a_k b_k| (Higham, Accuracy and Stability, §3.1),
    the shape of the fused FMA kernel's per-lane chain.  Intended proof: induction on n with the per-step
    (1 + δ) factors; then the lane butterfly adds log2(32) = 5 further roundings (bound exponent n + 5). -/
theorem fmaChain_error (u : ℝ) (hu : 0 ≤ u) (fl : ℝ → ℝ) (hfl : RoundsWithin u fl) (a b : ℕ → ℝ) (n : ℕ) :
    |fmaChain fl a b n - ∑ k ∈ Finset.range n, a k * b k| ≤
      ((1 + u) ^ n - 1) * ∑ k ∈ Finset.range n, |a k * b k| := by
  induction n with
  | zero => simp [fmaChain]
  | succ n ih =>
    obtain ⟨δ, hδ, hfl'⟩ := hfl (a n * b n + fmaChain fl a b n)
    rw [fmaChain, hfl', Finset.sum_range_succ, Finset.sum_range_succ]
    set F := fmaChain fl a b n
    set E := ∑ k ∈ Finset.range n, a k * b k
    set S := ∑ k ∈ Finset.range n, |a k * b k|
    set p := a n * b n
    have hS : 0 ≤ S := Finset.sum_nonneg (fun _ _ => abs_nonneg _)
    have hP : 1 ≤ (1 + u) ^ n := one_le_pow₀ (by linarith)
    have hES : |E| ≤ S := Finset.abs_sum_le_sum_abs _ _
    have hF : |F| ≤ S + |F - E| := by
      have h := abs_add_le (F - E) E
      rw [sub_add_cancel] at h
      linarith
    have key : (p + F) * (1 + δ) - (E + p) = (F - E) + δ * (p + F) := by ring
    rw [key]
    have h1 : |(F - E) + δ * (p + F)| ≤ |F - E| + u * (|p| + |F|) := by
      calc |(F - E) + δ * (p + F)| ≤ |F - E| + |δ * (p + F)| := abs_add_le _ _
        _ = |F - E| + |δ| * |p + F| := by rw [abs_mul]
        _ ≤ |F - E| + u * (|p| + |F|) := by
          gcongr
          exact abs_add_le _ _
    have h2 : (1 + u) * |F - E| ≤ (1 + u) * (((1 + u) ^ n - 1) * S) :=
      mul_le_mul_of_nonneg_left ih (by linarith)
    have h3 : u * |F| ≤ u * (S + |F - E|) := mul_le_mul_of_nonneg_left hF hu
    have h4 : u * |p| ≤ ((1 + u) ^ (n + 1) - 1) * |p| := by
      apply mul_le_mul_of_nonneg_right _ (abs_nonneg _)
      rw [pow_succ]
      nlinarith
    have h5 : ((1 + u) ^ (n + 1) - 1) * (S + |p|) =
        (1 + u) * (((1 + u) ^ n - 1) * S) + u * S + ((1 + u) ^ (n + 1) - 1) * |p| := by
      ring
    rw [h5]
    nlinarith [h1, h2, h3, h4]

end TqtFusedGemvSpec
