# Lean 4.36.0 verification record

**Result:** the three Lean files were kernel-checked on 2026-12-05 by `lake build`:
- Toolchain: Lean `4.36.0`, Mathlib `v4.36.0`.
- Outcome: exit 0, `Build completed successfully (6378 jobs)`, 0 errors.
- No `sorry`, `admit` or `axiom` command remains, and no `native_decide` or `bv_decide` tactic is used.
- All 24 stated theorems depend only on Lean's standard axioms `propext`, `Quot.sound` and `Classical.choice`. Three depend on none.

The words `native_decide` and `bv_decide` appear only inside comments: "Intended proof: …" notes and the header saying neither tactic is used. `scripts/naming_audit.py` checks the code with comments removed.

## Files and hashes

The shipped `.lean` files differ from the kernel-checked originals in comment text only: internal project and host names were replaced by neutral words. The code with comments removed is identical. Check it with `python scripts/lean_code_hash.py --check`.

| File | Kernel-checked original (sha256) | Code sha256 (comments removed) | Shipped file (sha256) |
|---|---|---|---|
| `lean/TqtDecodeSpec.lean` | `53af479afd7ac1a66446463a98e7495ae1a0691768647b743af62895f031a1f9` | `051651f766f37c38f8914aa0d9ac2b719e9c250235a1f0df4a3af1ba5da3d178` | `d6a3bb9429d3a454095a2866817c117e508252563f4a3d6ee8be345c3ada3750` |
| `lean/TqtFusedGemvSpec.lean` | `21d261f5d74671721641e346fa4d688413202a5f23f6e8704ff043fc1674f6e2` | `20c9845ed6d6681db41a5295c89ba319baaad8a598126d917de37cee88381a0a` | `f08c4e30d1cb2ef7531f87153b346019ef3121dfae72b1aebe04c06c8c223e32` |
| `lean/TqtAxioms.lean` | `c03f4d641a34a4d44c0dca634a8b8ba9ea1823ed5269bbaf8f8fe9e8b3f06c14` | `f56c60c702620500b47c3c728a47d709624502108cff77dfada07d4909e11cd4` | `c03f4d641a34a4d44c0dca634a8b8ba9ea1823ed5269bbaf8f8fe9e8b3f06c14` (byte-identical) |

| Item | Value |
|---|---|
| `lean-toolchain` | `leanprover/lean4:v4.36.0` (byte-identical to the checked build) |
| `lake-manifest.json` | Mathlib `v4.36.0` (byte-identical to the checked build) |
| `lakefile.toml` | Adapted for this folder: the three libraries use `srcDir = "."`. The checked build kept `TqtDecodeSpec.lean` in a separate source folder. Not rebuilt in this layout |
| Theorem count | `TqtDecodeSpec.lean` 42 theorems (11 stated), `TqtFusedGemvSpec.lean` 23 theorems (13 stated): 65 in all, 24 stated |
| Build host | 6-vCPU Linux x86-64, CPU only; 589.77 s, peak RSS 26.5 GB (the kernel check of H·H = 128·I) |

## Transcripts (`lean/transcripts/`)

| File | Content | sha256 of the original log |
|---|---|---|
| `build.log` | `lake build`: Lean / Lake versions, built targets, warnings (Mathlib "module system" notices and one unused section variable; no errors), `Build completed successfully (6378 jobs)` | `8f415f6e…` (byte-identical) |
| `axioms.log` | `#print axioms` of the 24 stated theorems (`TqtAxioms.lean`) | `80bcea44…` (byte-identical) |
| `statements.log` | `check_lean_statements.py`: every theorem statement and definition of the pre-discharge files occurs byte-for-byte in the proved files | `52c6135d…` (byte-identical; it names the original source folder) |
| `test_lean_defs.log` | `tests/test_lean_defs.py` L1–L7 on the build host | `51c3bc27…`; one substitution: a retired internal product name in the L3 line now reads "the reference spec decoder" |

## Re-checked in this repository (CPU only, no Lean toolchain)

- `python -B tests/test_lean_defs.py`: L1–L7 PASS. The test transliterates the computable definitions, checks the decidable statements numerically, and audits for `sorry`. It now imports `python/tqt/spec.py`, which equals the vendored spec it used before apart from one docstring word.
- `python -B scripts/check_lean_statements.py <pre-discharge root> .` against the pre-discharge statement files: `STATEMENTS_OK` (11 + 13 theorem statements, 14 + 11 definitions identical).
- `python -B scripts/lean_code_hash.py --check`: `LEAN_CODE_IDENTICAL`.

**Not re-run here:** `lake build` in this repository's layout. No Lean toolchain is installed on the release host.

## Scope

Lean proves the mathematical specifications: decode, clamp, duality and error bounds. The link from the specifications to the CUDA and Metal kernels comes from two other checks: the differential transliteration in `tests/test_lean_defs.py`, and the silicon parity tests (`README.md`). It is not a proof.
