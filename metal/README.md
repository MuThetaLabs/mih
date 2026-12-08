# Apple M4 Metal kernels

**Status:** these are the Metal sources that passed parity on a 16 GB Apple M4 Mac mini (macOS 26.5.2) on 2026-12-05. They were not re-run for this repository, because the Mac was offline when it was assembled. The only edits are the reference paths in the two `verify_*.py` scripts, which now point at this repository's layout.

| File | What it is | Verified on the M4 (2026-12-05) |
|---|---|---|
| `tqt_metal.metal` | TQT-c2 zero-LUT decode and the Hadamard-dual fused GEMV (`KV` = 4, 5, 6, 8; `B` = 1 and 4) | Decode `rot=0` / `rot=1`: **0 bitdiff** on 64 blocks per rate vs `python/tqt/spec.py`. TQT-CLAMP-1: adversarial scale words (`0x7C00`, `0xFC00`, `0x7E00`, `0xFFFF` …) all read as `0x7BFF`, 0 bitdiff, 0 NaN. Fused GEMV `rel-L2` 0.9–1.8e-7 |
| `tqt_kv_metal.metal` | TQT-KV GQA-grouped split-K decode attention with LSA-16/32 page residuals (`KV` = 4, 5) | Parity vs `tests/gpu/tqt_kv_core.py` on all cases, 0 NaN / Inf. Speed vs split-K FP16 on the same M4: **1.14×** (`KV=4`, 4K–64K), 1.12× (`KV=5`), 1.05–1.07× with LSA-32 |
| `tqt_metal_runner.mm`, `tqt_kv_metal_runner.mm` | Objective-C++ host runners: load the `.metal` source, run verify and bench modes | — |
| `verify_tqt_metal.py`, `verify_tqt_kv_metal.py` | Python drivers of the runners (standard library + the references) | — |

## Build and run (on a Mac)

Run these from the repository root:

```bash
mkdir -p build
clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation metal/tqt_metal_runner.mm -o build/tqt_metal_runner
clang++ -O3 -std=c++20 -fobjc-arc -framework Metal -framework Foundation metal/tqt_kv_metal_runner.mm -o build/tqt_kv_metal_runner
python3 metal/verify_tqt_metal.py
python3 metal/verify_tqt_kv_metal.py
```

The runners compile the `.metal` source at run time with `MTLDevice newLibraryWithSource:`. Bit-exact decode uses `MTLMathModeSafe`. The test Mac had the Command Line Tools without full Xcode, so the offline `xcrun metal` compiler was absent and the `.metal` files were never compiled ahead of time.

## Not in this folder

- **The full 40-layer M4 decode engine:** not included. This covers the MoE GEMV, the GDN kernels and the long-context serving receipts in the main README.
- **A `custom_m4_metal.patch`:** no verified copy was available when this repository was assembled. It is not included, and no substitute was written.
