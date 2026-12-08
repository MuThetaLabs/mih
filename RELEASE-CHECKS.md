# Release checks (release candidate r3, CPU only, 2026-12-07)

Verified offline with `TQT_FORBID_GPU=1 OMP_NUM_THREADS=1` (Python 3.12, NumPy 2.5.5, pytest 9.2.0). No GPU work was run during staging, and no model, cache, or checkpoint was read or hashed.

| # | Command | Result |
|---|---|---|
| 1 | `TQT_FORBID_GPU=1 OMP_NUM_THREADS=1 python -B -m pytest -p no:cacheprovider -v tests/` | **20 passed**, 0 failed (85.5 s): `test_tqt_flagship_cpu.py` 7, `test_tqt_kv_r2_cpu.py` 12 (T1-T4, T6-T12, park / restore, `n_cand` 1-5), `test_lean_defs.py` 1 (L1-L7) |
| 2 | `python -B scripts/naming_audit.py` | `NAMING_AUDIT_OK (0 findings across 71 files)`. Lean code: 0 `sorry` / `admit` / `native_decide` / `bv_decide`, 0 `axiom` declarations |
| 3 | `python -B scripts/lean_code_hash.py --check` | `LEAN_CODE_IDENTICAL` (3/3 `.lean` files match kernel-checked hashes in `lean/VERIFICATION.md`) |
| 4 | `python -B scripts/verify_manifest.py` | `MANIFEST_OK` (70 tracked files verified against `MANIFEST.json`) |
| 5 | External privacy, credential, and authorship audits (run from outside the repository) | **0 findings / 0 hits** across all 71 files (no keys/tokens, no private IPs/hostnames/paths/emails, no weight files, no cache dirs) |
| 6 | CUDA compile (carried from identical `.cu` / `.hpp` sources verified with nvcc 13.2 + MSVC) | All 8 `.cu` files compile clean for `sm_89`; `kv_tqt_test` links rc 0; `ref_host.cpp` compiles rc 0 |

## Not run during CPU-only staging

| Check | Why | Where it is covered |
|---|---|---|
| `./build/kv_tqt_test` (device) | CPU-only staging host | Engine-integrated T1-T12 passed on RTX 4090 Laptop (`L2`/`L3`). Standalone binary compiles clean |
| `tqt_kv_r3_parity` (24 device checks) | CPU-only staging host | Identical kernel and harness passed 24/24 on NVIDIA L4 (`K1`) and RTX 3090 (`K2`) |
| Metal (`metal/`) | Separate Apple Silicon host | Identical `.metal`/`.mm` sources verified on Apple M4 (`M1`/`M2`) |
| `lake build` in this layout | Lean toolchain on separate verification host | Kernel-checked build of identical code (`LEAN_CODE_IDENTICAL`, `lean/VERIFICATION.md`) |
