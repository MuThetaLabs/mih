# Provenance of this release candidate (r3)

This tree was assembled on 2026-12-07 from verified source artifacts. Prior staging trees (`r1`, `r2`) were left untouched. No model weights, caches, or checkpoints are included or hashed. All hashes in `MANIFEST.json` are SHA-256 of repository source and documentation files.

## Sources

| Repository files | Origin | Notes |
|---|---|---|
| `include/kv_tqt.hpp`, `csrc/kv_tqt_seal_r2.cu` | Standalone extraction of TQT-KV sealing/packing kernels (`tqt` namespace) | Independent `tqt::TqtKvShapes` types; MIT notice for Strata-derived scaffold included in `LICENSE-NOTICE.md` |
| `csrc/tqt_kv_dual_attn_r3.cu`, `csrc/gqa_splitk_common.cuh`, `csrc/fp16_gqa_flash_baseline.cu`, `tests/gpu/*` | r3 fused TQT-KV attention kernel and standalone parity/bench harness | Parity verified 24/24 on NVIDIA L4 (`K1`) and RTX 3090 (`K2`) |
| `lean/*.lean`, `lean/lean-toolchain`, `lean/lake-manifest.json`, `lean/transcripts/`, `tests/test_lean_defs.py`, `scripts/check_lean_statements.py` | Kernel-checked Lean 4.36.0 + Mathlib proof build | Code hashes match `lean/VERIFICATION.md` verbatim (`LEAN_CODE_IDENTICAL`); 0 `sorry`, 0 custom axioms |
| `metal/*.metal`, `metal/*.mm`, `metal/verify_*.py` | Apple M4 Metal kernels and standalone runners | Byte-identical `.metal` / `.mm` sources from receipts `M1` and `M2` |
| `include/` (TQT-c2 headers), `csrc/` (TQT-c2 kernels, `tqt_kv_dual_attn.cu`), `python/tqt/*`, `tests/test_tqt_*.py`, `tests/cuda/kv_tqt_test.cu` | Written for this project (`Landauer Lab`) | Bit-exact CPU/CUDA TQT-c2 codecs, 4-tier SSD endurance controller, and CPU/CUDA test suites |
| `scripts/naming_audit.py`, `scripts/lean_code_hash.py`, `scripts/verify_manifest.py`, `.github/workflows/ci.yml`, `CONTRIBUTING.md`, `SECURITY.md` | Public repository hygiene, verification, and CI | Private release-gate regex auditors are run externally outside the public repository |

## Release hygiene confirmed for r3

- **Copyright & license:** `Apache-2.0`, `Copyright 2026 Landauer Lab` (confirmed in `LICENSE`, `NOTICE`, and `LICENSE-NOTICE.md`).
- **Receipts:** `README.md` includes verified receipts through 2026-12-07 (`V1`–`V3`, `L1`–`L3`, `K1`–`K2`, `M1`–`M5`) with explicit separation between active concurrent VRAM capacity and warm RAM-parked hot-swap capacity, plus honest `DROP` / falsification entries (`rebalance.py` on real 40-layer weights).
- **External privacy & authorship audit:** Verified externally against the entire `r3` tree (0 secrets, 0 private host/project identifiers, 0 weight binaries, 0 unverified attributions).
