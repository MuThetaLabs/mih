# Changelog

All notable changes to **`MuThetaLabs/mih`** (`tqt`) are documented in this file.

---

## [0.2.0] - 2026-12-09

Wave-50 silicon receipts, Exact `60 GiB` BF16 RealBench anchor, zero-VRAM `LSA-32 +-1` boundary halo verification, and 4 published negative results. All code, CUDA/Metal kernels, and `24/24` Lean `4.36.0` proofs (`65` lemmas, `0 sorry`, standard axioms only) remain unchanged from `v0.1.1`.

### Added
- **Exact `60 GiB` BF16 RealBench Anchor (`GCP l4-r26`, `max_tokens=131,072`):**
  - Anchored `Qwen4-35B-A3B` in exact BF16 at **`36/41 (87.8%)`** (`Suite A 18/20`, `Suite B 3/6`, `Suite C 15/15`, `0` repeat loops, `WT2 PPL 9.6047`).
  - Re-scored unadapted `MIH1` packs against exact BF16: `7.97 GiB` `Mih-4.1 Pro` hits **`34/41 (94.4% of BF16)`** (exact KL `0.03591`, beating `16.25 GiB` `UD-IQ4_XS` `25/41`), and `11.72 GiB` `Mih v4.4` hits **`35/41 (97.2% of BF16, 19/20 Suite A)`**.
  - Reported frozen-weight zero-leakage `S-Code` (`arXiv:2612.07455`) system scores strictly separate from raw codec quality: **`38/41`** (`80.00 W` Laptop RTX 4090) and **`40/41`** (`250.00 W` RTX 3090 & `16 GB` Mac Mini M4 at `0` OS swap-outs).
- **Wave-50 Haro Engine Consumer Silicon Receipts (`MIH1` + `TQT-KV` + `LSA-32 +-1`):**
  - **24 GB RTX 3090 (`250.00 W` exact cap, `VM r25..r28`, `22,975` NVML samples, `0` breaches, `0` prod Xids, max `71 C`):** `3.00M` (`3,000,022` tok, `12x` YaRN, `LSA-32 +-1` halo `+7.27 us` `0 B` extra KV) `100%` pure physical VRAM (`3/3` boundary needles, `2,649.5` pf / `307.80` dec, `538 MiB` free; clean `VRAM_OOM` at `3.25M`); `RI-181` multi-serve (`C=4..40`, `139/139` passphrases, `0` bleed) reaching **`442.94 agg`** (`C=32`, `+20.5%`), **`542.62` concurrent sum** (`C=16`), and **`C=40` `440.99 agg`** (`2 MiB` free; `C=48` OOM; `Mih-4.1 Daily` `C=12` `283.08 agg / 350.82 sum`; `QSA 4.32x`, `Q8_0 TC 1.84x`, `GDN 1.65x`, CUDA Graph recaptures `172 -> 12`); `4x256K` (`991K` KV, `283.58 agg`); **Tiered KV Paging (`Ping-Pong Prefetch`)** `51.28x` warm TTFT; `4/4` **Native Vision (BF16)** (`184-237 tok/s`).
  - **16 GB Laptop RTX 4090 (`80.00 W` exact cap, `R32..R34`, `16,973` NVML samples, `0` thermal latches, `0` WDDM):** `1.25M` pure-VRAM KV `3/3` verbatim (`919.0` pf / `70.3` dec, `1,141 MiB` free); strict `40/40L` limits (`512K`, `C=8` `89.25 agg`, `4x96K`); elastic `0`-WDDM limits (`C=32` `45.06 agg`, `4x192K` `530K` live); `RI-171` 128-expert VRAM pinning (`0.0 MiB` overhead, `+52.9%` relative VRAM expert hit `14.72% -> 22.50%`, `20/20` Suite A bit-exact, `-3.58%` wall); `24/24` `26K` GraphRAG CoW (`16.66x-18.85x` TTFT, `3.1 us` LoRA swap); `4/4` **Native Vision (BF16)** (`+19.7%` vs GGUF).
  - **16 GB Mac Mini M4 (`MAC_R12..R15`, Metal `haro-server`, strictly `0` OS swap-outs `673,789 -> 673,789`):** `RI-181` `2.25 MiB` CPU (`0 B` GPU) lossless `PLD-Pool` + batched `DFlash2 K=4` hitting **`61.02 tok/s` concurrent sum** (`54.05` wall, `+29.7%`, `C=4`), **`67.63 tok/s` (`1.64x` bit-exact)** `B=1` edits, and `51.57` sum (`C=8`, `92.9%` cross-stream hits); `384K` pure Metal (`512K` OOM `12.51 > 11.84 GiB`) / `768K` `--fit 512` (`0` OOM, `0` swaps); `24/24` NVMe CoW GraphRAG (`291.4x` TTFT); `4/4` **Native Vision (BF16)** (`25.3x` T2 TTFT).
  - **12 GB RTX 2060 (`125.00 W` cap, `<= 87 C`, `0` swap):** `1.90x` `MIH1` CUDA kernel speedup over GGUF, `250K` `3/3` verbatim needles (`47.8-54.4 tok/s`), `4/4` **Native Vision (BF16)**, and `29/31` (`93.5%`, `0` loops).
- **4 Published Negative Results (`Dropped or not shippable`):**
  1. `H_64` and two-sided `RHT64` residual rotations (`l4-r26`, `+0.00 dB` SQNR, worse Top-1 and Vision KL) -> **DROP**.
  2. Blind `+0.30` additive `RI-171` MoE router logit boosting (`VM r25` `p=1.0`, `M4` `32/35 vs 34/35`) -> **NOT SHIPPED** (use `RI-171` strictly for zero-distortion VRAM pinning).
  3. `256K` `1x` RoPE `tqt_kv4` single-subword flip policy (`q4_0 --kv-grow` at `256K`, `tqt_kv4` at `512K..1.25M`).
  4. `C >= 4` PCIe-offloaded `Mih-Daily` routing policy on `16 GB` (`100%`-VRAM `MIH1 Base`).
- **Prior Art:** Added `S-Code` (`arXiv:2612.07455`), `TileKV`, and `RadixArk DFlash2` alongside existing credits.

### Changed
- Standardized speculative-drafting documentation on `DFlash2 K=8/4` (`--draft-tap block-input --draft-conf 0.50`) and canonical product naming (**Haro Engine**, **Tiered KV Paging** with **Ping-Pong Prefetch**, **Native Vision (BF16)**).

---

## [0.1.1] - 2026-12-07

Initial public Apache-2.0 release (`HEAD 7d770b9`):
- Zero-LUT `TQT-c2` and `TQT-KV` CUDA (`sm_75..sm_120`) and Apple Metal kernels, `41.0 KiB` shared-memory Viterbi 64-token `SealKV` sealing (`k_mu` / `v_mu`), and `tqt` Python package + CPU test suite.
- `24/24` stated Lean `4.36.0` + Mathlib theorems (`65` lemmas, `0 sorry`, standard axioms only) with `lean_code_hash.py` and `verify_manifest.py`.
- `35B` to `1.1T` MoE scaling receipts (`DeepSeek-V4.1-Flash` `552B` and `Amazon-FMR/Ergo` `1.1T` 4-layer pilots), `Mih-3.8` exact KL `0.030345`, 40-layer `SealKV B=64` `1.72x` compounding KL reduction, and initial RTX 3090 / Laptop RTX 4090 / Apple M4 16 GB receipts.
