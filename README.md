# Mih (`tqt`) - Table-Free Trellis Quantization for LLM Weights and KV Caches

**Mih** is MuTheta Lab's open-source quantization codec and kernel suite (`MuThetaLabs/mih`), implemented as the `tqt` Python package, CUDA and Apple Metal kernels, and Lean `4.36.0` proofs.

TQT is a family of register-decoded trellis codes: no lookup table is read on the GPU or Mac at decode time. It has two uses:
- **TQT-c2 (`MIH1`)** weights, at `1.60` (`5` trits/byte base) and `2.125` / `2.625` / `3.125` / `3.75` / `4.125` bits per weight with progressive Lloyd-Max residuals (`RES1..RES4-LM`);
- **TQT-KV** KV caches, at `2.125` or `2.625` bits per value (`3,040 B/tok` at `KV4`), with SealKV-style 64-token open-block sealing and zero-VRAM `LSA-32 +-1` neighbor-page halos.

License: Apache-2.0 (`LICENSE`, `NOTICE`, `LICENSE-NOTICE.md`). See [`CHANGELOG.md`](CHANGELOG.md) for the `v0.2.0` release delta.

## Prior art (read this first)

TQT builds directly on the work below. The ideas listed are theirs.

| Work | What TQT takes from it |
|---|---|
| **SealKV** - Lijie Yang, Tri Dao, Ravi Netravali, Rajarshi Saha, Muhammed Fatih Balin (Dec 2026, `arXiv:2612.02036`) | Online trellis-coded KV compression, **open-block sealing**, and CPTC. TQT-KV's 64-token sealing follows SealKV |
| **tqLLM** - David Y. Tan and contributors (Apache-2.0, `github.com/turbo-tan/tqllm` @ `559f40f`); **TQV-12 / TQT** - Scoobylolo | The 4-bit TQT block layout and the `c2` hash-mixing constants |
| **QTIP** - Tseng, Sun, Hou, De Sa (NeurIPS 2024) | Computed-codebook trellis quantization (`3INST` / `1MAD`) |
| **StreamingLLM** - Xiao et al. (2023 / ICLR 2024, `arXiv:2309.17453`) | Attention sinks: TQT-KV keeps cells `0..63` in FP16 |
| **TensorLean** - Qiang, Yang, Rong, Gu (`arXiv:2612.05654`, Apache-2.0) | The Lean 4 PTX opcode model |
| **S-Code** (`arXiv:2612.07455`) | Zero-leakage frozen-weight Pass-1 sandbox error rule distillation used in system-level Suite B evaluations (reported strictly separate from raw codec quality) |
| **TileKV** (Yonsei Univ.) & **RadixArk DFlash2** | Prefix-read scheduling prior art and parallel block-diffusion speculative draft baseline (`DFlash2 K=8/4`, `--draft-tap block-input --draft-conf 0.50`) |
| **Strata** (MIT), **llama.cpp / ggml** (MIT), **BasinKV**, **vLLM** (PagedAttention) | Serving engine foundations, baselines, and paged KV layout |

## What is new here

Each item names where it lives and what verified it.

| Contribution | Where | Evidence |
|---|---|---|
| Zero-LUT ALU trellis decode (4-window ILP, `add.rn.f16x2`) with `TQT-CLAMP-1` (`scale <= 0x7BFF`): no NaN or Inf from any scale word | `include/kv_tqt.hpp`, `csrc/tqt_kv_dual_attn_r3.cu`, `metal/` | Bit-exact vs the host reference on CUDA and Metal (`64/64` zero-spill `sm_86` kernels; receipts below) |
| `41.0 KiB` nibble-packed Viterbi back-pointers (`s_bp[64][512]`, below the `48 KiB` default shared-memory carve-out) | `csrc/kv_tqt_seal_r2.cu` | With 64-token staging, removes per-token encode cost: `237.6 -> 252.8 tok/s` on RTX 3090 RealBench (receipt `V1`) |
| Per-64-token FP16 mean centering of K and V (`k_mu` / `v_mu`) before coding | `csrc/kv_tqt_seal_r2.cu`, `python/tqt/kv_seal_r2.py` | `+9.77 dB` SQNR on DC-biased K/V on RTX 3090 (`V1`); `+10.0 dB` (`kv4`) and `+9.9 dB` (`kv5`) in CPU reference (`tests/test_tqt_kv_r2_cpu.py`); `1.72x` lower 40-layer compounding KL (`K3`) |
| Rewind hydration with stage-half block tags: a rewind re-reads exact FP16 rows when staged, the lossless sink for block 0, and decoded rows when the stage moved on | `csrc/kv_tqt_seal_r2.cu` | Device tests `T10..T12` on an RTX 4090 Laptop (`L2`) |
| Exact conversation-cache park / restore of a TQT-KV session | **Haro Engine** (`MuThetaLabs/haro`, staged separately) | `256K` `COMPARE_EXACT` vs a cold read (`L2`); `21/21` `COMPARE_EXACT` for SealKV (`L1`); `51.28x` warm TTFT via **Tiered KV Paging** (`Ping-Pong Prefetch`, `V5`) |
| Lean `4.36.0` + Mathlib proofs of the decode specification and fused-GEMV duality: `0 sorry`, `0` custom axioms | `lean/` | `lean/VERIFICATION.md`: kernel-checked build transcript, `24/24` stated theorems (`65` total lemmas) on `[propext, Classical.choice, Quot.sound]` |

## Exact `60 GiB` BF16 RealBench Anchor vs `MIH1` Champions (`v0.2.0`, 2026-12-09)

All 41-task RealBench runs (`20` Suite A coding + `6` Suite B multi-turn agent + `15` Suite C math) run on `Qwen4-35B-A3B` at **`max_tokens=131,072`** (`0` output truncations) under continuous hardware power/swap guards. Raw unadapted precision is strictly separated from zero-leakage frozen-weight `S-Code` (`arXiv:2612.07455`).

| Configuration | Footprint | Exact KL vs BF16 | Suite A (20) | Suite B (6) | Suite C (15) | Total (41) | Loops | Scope |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Exact BF16 Reference (`l4-r26`)** | `60.0 GiB` | `0.00000` | `18/20` | `3/6` | `15/15` | **`36/41` (`87.8%`)** | `0` | Raw unadapted ceiling (`96 GB` Blackwell) |
| `UD-IQ4_XS` (`4.33 bpw` GGUF) | `16.25 GiB` | `0.05125` | - | - | - | `25/41` (`61.0%`) | - | Raw unadapted GGUF baseline |
| **`Mih-4.1 Pro` (`MIH1`, `l4-r22c`)** | `7.97 GiB` Base / `20.16 GiB` pack | `0.03591` | `17/20` | `2/6` | `15/15` | **`34/41` (`82.9%`)** | `0` | Raw unadapted (**`94.4%` of Exact BF16**) |
| **`Mih v4.4` (`MIH1`, `l4-r24c`)** | `11.72 GiB` Base | `0.02633` | `19/20` | `1/6` | `15/15` | **`35/41` (`85.4%`)** | `0` | Raw unadapted (**`97.2%` of Exact BF16**) |
| **`Mih-4.1` + frozen `S-Code` (Laptop 4090)** | `7.97 GiB` Base | (frozen weights) | `17/20` | `6/6` | `15/15` | **`38/41` (`92.7%`)** | `0` | `80.00 W` exact `16 GB` Laptop RTX 4090 (`R32`) |
| **`Mih-4.1` + frozen `S-Code` (3090 / M4)** | `7.97 GiB` Base | (frozen weights) | `19/20` | `6/6` | `15/15` | **`40/41` (`97.6%`)** | `0` | `250.00 W` RTX 3090 (`VM r23`) & `16 GB` Mac Mini M4 `0` swaps (`MAC_R12`) |

## Verified receipts (as of 2026-12-09, `v0.2.0` Wave 50)

Every row names its hardware, exact power cap, throughput mode (Novel vs Edit; Per-Stream vs Aggregate/Concurrent-Sum), and scope. Engine rows ran `TQT-KV` and native `MIH1` weights inside **Haro Engine** (`High-Density CUDA/Metal Inference Engine`, staged separately under `MuThetaLabs/haro`, crediting upstream `Strata` and `llama.cpp / ggml`) on `Qwen4-35B-A3B`; that serving engine is not part of this repository.

### `v0.2.0` Wave-50 Haro Engine Consumer Silicon Receipts (`MIH1` + `TQT-KV` + `LSA-32 +-1`)

| ID | Hardware & Cap | Result |
|---|---|---|
| **V5** | **RTX 3090 24 GB**, `250.00 W` exact cap (`VM r25..r28`, `22,975` NVML samples, `0` breaches, `0` prod Xids, max `71 C`) | **Pure physical VRAM `3.00M` (`VERIFIED_LIMIT`):** `3,000,022` tokens (`12x` YaRN, warp-0 register-only `LSA-32 +-1` halo `+7.27 us` `0 B` extra KV) passed **`3/3` boundary needles** at `2,649.5 tok/s` prefill and **`307.80 tok/s` decode** (`23,590 MiB` peak, `538 MiB` free; clean physical `VRAM_OOM` at `3.25M`, `100%` in physical VRAM with zero paging). **`RI-181` Multi-Serve (`VM r28`, `haro-server`, `139/139` passphrases, `0` bleed):** `MIH1 Base` shatters `C=1` (`368.39`) across `C=4..40`: `C=4` `386.05`, `C=16` `432.64 agg` (**`542.62` concurrent sum**, `33.91/slot`), `C=32` **`442.94 agg`** (`+20.5%`, `539.08` sum, `16.85/slot`), **`C=40` `440.99 agg`** (`13.17/slot`, `2 MiB` free; `C=48` `VRAM_OOM`); `Mih-4.1 Daily` scales `236.20` (`C=1`) -> **`283.08 agg / 350.82 sum`** (`C=12`); `C=16` kernel wins: `QSA 4.32x` (`6.70 -> 1.55 ms`), `Q8_0 TC 1.84x` (`12.87 -> 7.00 ms`), `GDN 1.65x`, CUDA Graph recaptures `172 -> 12`. Pure-VRAM `4x256K` (`991K` KV, `283.58 agg`, `73.23/slot`), `8x64K` (`336.12 agg`). Single-stream: `405.0` novel (`MIH-Base`) / up to `1,330.5 tok/s` bit-exact edit. **Tiered KV Paging (`Ping-Pong Prefetch`)**: `51.28x` warm TTFT (`10,605 -> 206.8 ms`). **`4/4` Native Vision (BF16)** (`184-237 tok/s`, `356 MiB` free, `0` recaptures). |
| **L5** | **Laptop RTX 4090 16 GB**, `80.00 W` exact cap (`R32..R34`, `16,973` NVML samples, `0` thermal latches, `0` WDDM) | **Pure-VRAM KV `1.25M` record (`R34`):** `1,250,000` tokens (`5x` YaRN, `3.61 GiB` KV in VRAM) passed `3/3` verbatim needles (`919.0` pf / `70.3` dec, `1,141 MiB` free, `0` WDDM). Strict `40/40L` pure-VRAM limits: `512K`, `C=8` (`89.25 agg / 21.85/slot`), `4x96K` (`264K` live, `4/4`). Elastic mapped-host `0`-WDDM limits: `C=32` (`45.06 agg / 1.97/slot`) & `4x192K` (`530K` live, `4/4`). **`RI-171` 128-expert VRAM pinning (`0.0 MiB` overhead):** VRAM expert hit `14.72% -> 22.50%` (`+52.9%` relative), `20/20` Suite A bit-exact (`-3.58%` wall). Native `MIH1` kernel `2.13x` faster than GGUF (`124.40 us` at `T=8`, `6.12x` boot). Single-stream: `251.2` novel / `716.7` edit; `24/24` `26K` GraphRAG CoW (`16.66x-18.85x` TTFT, `3.1 us` LoRA swap); `6/6` **Tiered KV Paging (`Ping-Pong Prefetch`)** `14.57x`; **`4/4` Native Vision (BF16)** (`+19.7%` vs GGUF, `0` vs `849` evicted experts). |
| **M7** | **Apple M4 16 GB (Mac Mini)**, Metal `haro-server` (`MAC_R12..R15`, strictly **`0` OS swap-outs** `673,789 -> 673,789`, down from `667,160`) | **`RI-181` `2.25 MiB` CPU (`0 B` GPU) lossless `PLD-Pool` + batched `DFlash2 K=4`:** `C=4` shared-repo hits **`61.02 tok/s` concurrent sum** (`54.05` wall, `+29.7%`, `15.26/slot`, `77.6%` PLD hit, `8/8` needles, `0` bleed); `B=1` bit-exact code edits jump `41.13 -> 67.63 tok/s` (`1.64x`); `C=8` `51.57` sum (`92.9%` cross-stream hits, `16/16`). Native `MIH1` Metal kernel `2.52x` vs GGUF (`155.5 tok/s` at `T=8`). Pure-Metal `384K` (`3/3` verbatim; `512K` hits physical OOM at `12.51 > 11.84 GiB`) / `--fit 512` `768K` (`0` OOM, `0` swaps). `24/24` NVMe CoW GraphRAG (`291.4x` TTFT, `0.45 ms` LoRA, `0.015 ms` router mask); **`4/4` Native Vision (BF16)** (`25.3x` T2 TTFT, `25.07 tok/s`). |
| **T1** | **RTX 2060 12 GB** (`sm_75`, `125.00 W` cap, `<= 87 C`, `0` swap) | `1.90x` faster `MIH1` CUDA kernel than GGUF (`1,111 Gweight/s` at `T=16`), `250K` `3/3` verbatim needles (`47.8-54.4 tok/s`), **`4/4` Native Vision (BF16)**, and `29/31` (`93.5%`, `0` loops) RealBench stand-in. |

### Historical `v0.1.1` TQT-KV Engine Receipts (Preserved Verbatim)

| ID | Hardware | Result |
|---|---|---|
| **V1** | RTX 3090 24 GB, `250.00 W` cap; `UD-Q3_K_XL` | **`--kv tqt_kv4`** (`2.125 bpw` + `0.25 bpw` `mu`). `1M` YaRN context fully in VRAM (`23.27 GiB` peak, `433 MiB` free, all `10,240` experts resident): `1/1` needle verbatim exact at `749,990` tokens, `43.5 tok/s` decode. 41-task RealBench: A `85.0%`, B `50.0%`, C `100%`, `0%` repeat loop, `100%` JSON, `252.8 tok/s` (`2.44x` `llama.cpp b12969` at `103.8 tok/s`). |
| **V2** | RTX 3090, `250.00 W`; `UD-Q3_K_XL` | `25 x 256K` sessions (`6.30M` tokens; `24` parked in host RAM + `1` live), `1,012.92 MiB` per parked `256K` session. Host-RAM -> VRAM swap-in `62.6-64.8 ms` DMA, `0` cross-session bleed in `8` probes. RealBench: A `85.0%`, B `83.3%`, C `100%`, `252.0 tok/s`. |
| **V3** | RTX 3090 24 GB, `250.00 W` cap; `64 GB` host RAM; `UD-Q3_K_XL` | **Active concurrent VRAM:** `256K B=8` (`2.023M` active tokens, `42.0 tok/s` agg); `1M B=4` (`52.6 tok/s` agg); `1M B=1 --kv-grow` (`116.3 tok/s`, `-3.19 GiB` VRAM). **Warm RAM-parked Tiered KV Paging (labeled separately from active batch):** `58 x 64K` (`25.4 ms` DMA), `37 x 128K` (`40 ms`), `25 x 256K` (`63 ms`), `12 x 512K` (`129 ms`), `7 x 1M` (`7.00M`, `242-245 ms` DMA @ `17.4 GB/s`, `2/2` verbatim, `0` bleed). |
| **V4** | RTX 3090 24 GB, `250.00 W` cap (`0` Xids); `UD-Q3_K_XL`; `tqt_kv4` + `DFlash2` | `4 x 256K` (`1.003M` tok) SSE (`max_tokens=131,072`): `227.38 tok/s` (`B=1` **Tiered KV Paging** `Ping-Pong Prefetch`, `4/4` needles, `0` bleed, `100%` hidden DMA) and `252.38 tok/s` (`B=2` Triple-Slot); `0K..256K` geomean `341.93 tok/s` (`395.83 tok/s` `256K` code edit); `236K` cold prefill `2,246 tok/s`. Note: `DFlash2 K=8` later switched to `--draft-tap block-input --draft-conf 0.50` to eliminate `b=8` Suite B drift (`0%` loops in `V5`). |
| **L1** | RTX 4090 Laptop 16 GB, `80.00 W`; `UD-IQ2_XXS`; SealKV `q3` | Conversation-cache exactness: `COMPARE_EXACT` `21/21`. `256K` snapshot `1,884,529,872 B`. RealBench KEEP: A `80.0%`, B `66.7%`, C `100%`, `179.7 tok/s`. |
| **L2** | RTX 4090 Laptop, `80.00 W`; `UD-IQ2_XXS`; `tqt_kv4` (initial build) | Device tests: sealing `T1..T12` PASS; park/restore `G0..G9` PASS. `256K` snapshot `1,447,927,632 B` (`-23%` vs `L1`). Initial RealBench DROP; superseded by `L3`. |
| **L3** | RTX 4090 Laptop 16 GB, `80.00 W` cap; `UD-IQ2_XXS`; `tqt_kv4` | 41-task RealBench KEEP: `36/41` (`87.8%`), Suite A `85.0%`, Suite B `66.7%`, `0%` loops, Suite C `100%`, `177.1 tok/s`. `17 x 256K` warm RAM-parked sessions (`< 450 ms` restore, `0` bleed, max `81 C`, `0` throttle). |
| **L4** | RTX 4090 Laptop 16 GB, `80.00 W` cap (`0` latches); `UD-IQ2_XXS`; `tqt_kv4` + `DFlash2` | 41-task RealBench KEEP: `36/41` (`87.8%`) at `227.3 tok/s` (`+28.3%` vs `L3`), `10,240/10,240` resident experts (`664 MiB` free), `2 x 256K` (`507.8K` tok) `124.95 tok/s` (`2/2` needles, `99.999%` hidden DMA); fused prefill `4.95x-7.69x` (`1,754.3 tok/s` at `8K`, `1,552.3 tok/s` at `256K`). |

### TQT-KV attention kernels and 40-layer end-to-end SealKV centering

| ID | Hardware | Result |
|---|---|---|
| **K1** | NVIDIA L4, `72.00 W` (two runs) | r3 fused kernel (`csrc/tqt_kv_dual_attn_r3.cu`): parity **`24/24`** both runs. vs FP16 split-K FlashDecoding: **`3.06x` / `3.05x`** at `65K` (`kv4`); `2.58x` / `2.75x` at `256K` (`kv4`); `2.39x` / `2.47x` at `256K` with fused `LSA-32` (`kv5`). `168` registers, `0` prepass kernels. |
| **K2** | RTX 3090, `250.00 W` | r3 parity `24/24`; at `256K` vs FP16 split-K: **`1.46x`** (`kv4`, `482.8 us`), `1.44x` (`kv5`), `1.29x` with fused `LSA-32`. |
| **K3** | NVIDIA L4, `72.00 W`; `Qwen4-35B-A3B` 40L (`10` QSA layers, `4K` context) | **Full-40L compounding logit KL (`sealkv_b64_tqt_kv4`):** cut E2E KL **`1.72x`** (`0.2315 -> 0.1349`), p95 KL **`2.20x`** (`1.032 -> 0.469`), and lifted Top-1 agreement **`+4.30 pp`** (`90.23% -> 94.53%`), beating `B=32` (`0.2704` KL). Negative finding: `sealkv_b32_tqt_kv3` (`3.625 bpw`) did **not** beat unsealed `base_tqt_kv4` (`4.125 bpw`) end-to-end (`0.2575` vs `0.2315` KL). |
| **M1** | Apple M4 16 GB (Metal) | `metal/tqt_kv_metal.metal`: parity on all cases; `1.14x` vs split-K FP16 (`kv4`, `4K..64K`), `1.05-1.07x` with `LSA-32`. |

### TQT-c2 / Mih zero-GGUF weights: `35B` to `1.1T` scaling and Apple M4

| ID | Hardware / Model | Result |
|---|---|---|
| **W1** | NVIDIA L4, `72.00 W`; `Qwen4-35B-A3B` full 40L zero-GGUF **`TQT-2.625+RES3`** (`MIH-3.8`, multi-domain rare-expert `AWQ alpha=0.5`) | **Exact full-vocab KL `0.030345`** (**`-40.8%` vs `4.33 bpw` `UD-IQ4_XS` `0.051248`**), Top-1 **`93.803%`**, WT2 **`9.6717`** (`+0.26%` vs BF16 `9.6468`), Code **`1.7599`** (ties BF16 `1.7593`), held-out `code KL = 0.00247`, `math KL = 0.01092`; RealBench (`max_tokens=131,072`) passed **`15/15` (`100%`) Suite C math**. |
| **S1** | NVIDIA L4; **`DeepSeek-V4.1-Flash` (`552B`, MXFP4)**, 4-layer pilot (`L00/L14/L26/L39`, `1,536` experts, zero GGUF) | **`10/10` gates PASS:** `TQT-2.125 = 11.032 dB`, `TQT-2.625 = 13.9913 dB`, `TQT26+RES3-LM = 29.051 dB` (`+0.385 dB` vs uniform), `0` non-finite scales, `tqt_2p625 H0 = 7.99998 b/byte`. |
| **S2** | NVIDIA L4; **`Amazon-FMR/Ergo` (`1.1T`, MXFP4 ReLU^2)**, 4-layer pilot (`L01/L20/L43/L63`, `1,024` experts, zero GGUF) | **`10/10` gates PASS:** `TQT-2.125 = 11.0398 dB`, `TQT-2.625 = 14.0026 dB`, `TQT26+RES3-LM = 29.057 dB` (`+0.387 dB` vs uniform), `0` non-finite scales, `tqt_2p625 H0 = 7.99997 b/byte` (matches `Qwen4-35B` BF16 `11.033 / 13.992 dB` across `31.4x` parameter scale). |
| **M2** | Apple M4 16 GB | `metal/tqt_metal.metal`: decode **`0` bitdiff** (`KV` = `4, 5, 6, 8`; `rot` `0` and `1`). Real Qwen4 layer-0 expert-0 weights: `14.206 dB` SQNR (`KV=5`, `171.67 Gweight/s`), `11.210 dB` (`KV=4`, `174.00 Gweight/s`), `0` bitdiff. |
| **M3** | Apple M4 16 GB | Full-size 40-layer decode step + `256K` TQT-KV (capacity benchmark): `8.94 GiB` resident (`kv4`) / `11.03 GiB` (`kv5`), **`0` swap-outs**, `16.4 / 16.2 tok/s` at `256K`. |
| **M4** | Apple M4 16 GB; `UD-IQ2_XXS` | Custom Metal engine: 41-task RealBench `35/41` (A `85.0%`, B `50.0%`, C `100%`), `32.0 tok/s`. `256K` context: `3/3` needles verbatim at `19.26 tok/s`, `0` swap-outs. |
| **M5** | Apple M4 16 GB (Mac Mini); `UD-IQ2_XXS`; `tqt_kv5` + `--cache-ram 0` | 41-task RealBench KEEP: `36/41` (`87.8%`), Suite A `90.0%` (`+10.0 pp` vs stock), Suite B `50.0%`, Suite C `100%`, `-11.7%` thinking tokens, `29.9 tok/s`, `3.24x` smaller Metal KV, **`0` total swap-outs** (down from `667,160` on stock). `3/3` verbatim exact up to `384K` (`0` swap-outs). |
| **M6** | Apple M4 16 GB (Mac Mini); Metal `tqt_kv4` + `SealKV` mean centering | `4 x 256K` (`944K` tok) concurrent SSE (`max_tokens=131,072`): `8/8` (`100%`) deep needles, `0` bleed, `1.93 GB/s` `F_NOCACHE + APPLE_LZ4` NVMe restore (`656.6 ms` avg), `0` OS swap-outs. `SealKV` mean centering lifted `tqt_kv4` out of DROP (`16.7% -> 50.0%` Suite B, `0%` loops, `0` swaps). Superseded on speed by `M7` (`DFlash2 K=4` + `PLD-Pool`: `61.02` sum, `67.63` `B=1` edit, `0` swaps). |

Earlier receipts from `r1` release notes (not re-checked in this pass):
- GPU Viterbi encoder: `1.21 Tera-edge/s`.
- Fused GEMV: `2,528 Gweight/s` on RTX 3090.
- All 40 layers of `Qwen4-35B-A3B` encoded at `2.625 bpw` in `33.7 min` on an L4: `13.99 dB`; Suite A `14/20`; Suite C `7/15`.

### Lean

`lean/`: Lean `4.36.0` + Mathlib `v4.36.0`, `lake build` exit `0`. The two specification files hold `65` theorems (`42 + 23`); none uses `sorry`, `admit`, `native_decide`, or `bv_decide`. The `24` stated headline theorems depend only on `propext`, `Quot.sound`, and `Classical.choice`. Details and the build transcript are in `lean/VERIFICATION.md`.

## Dropped or not shippable (published negative results)

| Item | Verdict | Why |
|---|---|---|
| **`H_64` & Two-Sided `RHT64` residual rotations (`l4-r26`, `H1..H5`, `v0.2.0`)** | **DROP** | `+0.00 dB` SQNR gain (`32.000` vs `32.015 dB` `RES3-LM`; `37.671-37.682` vs `37.672 dB` `RES4-LM`), regressed Top-1 (`94.36%` vs `94.90%` raw) and Vision KL (`0.173-0.268` vs `0.139`), slowed `RHT64` `1.5x`. Proves base-trellis residuals are already i.i.d. Gaussian. |
| **Blind additive `RI-171 +0.30` MoE router boost (`VM r25` & `MAC_M4_R13`, `v0.2.0`)** | **NOT SHIPPED** | `-3.00` knockout of the 128 intersecting experts proved causal necessity (`McNemar p=0.00443`, `6.73x` wall collapse on 3090; `4.49x` on M4), but `+0.30` boost failed random placebo (`3090 p=1.0`, `M4 32/35 vs 34/35`). Use `RI-171` strictly for zero-distortion VRAM pinning (`-20.3%` tight-VRAM wall on 3090; `+52.9%` relative VRAM hit on 16 GB Laptop 4090). |
| **`256K` `1x` RoPE `tqt_kv4` single-subword flip (`Laptop R33`, `v0.2.0`)** | **FIX (Policy)** | `tqt_kv4` flipped 1 digit inside `BETA_KEY` at `256K` (`2/3`); switching `256K` to `q4_0 --kv-grow` locked exact `3/3` (`+4.8%` faster prefill), while `512K`, `1M`, and `1.25M` passed `3/3` on `tqt_kv4`. |
| **PCIe-offloaded `Mih-Daily` at `C >= 4` on `16 GB` (`Laptop R33`, `v0.2.0`)** | **FIX (Policy)** | Correct (`15/15`, `0` bleed) but dips to `199 MiB` free VRAM and `15.8-22.9 tok/s`; route `C >= 4` on `16 GB` to `100%`-VRAM `MIH1 Base + tqt_kv4` (`81.0-89.3 tok/s` agg, `0` WDDM). |
| TQT-KV `kv5` (`2.625 bpw`) on CUDA RTX 3090 | **DROP** | Dominated by `kv4` on RTX 3090: A `75.0%`, `238.3 tok/s` (`V1`). On Apple M4 Metal, `tqt_kv5` earned KEEP (`36/41`, `0` swap-outs, `M5`) while unsealed `tqt_kv4` dropped on Suite B (`16.7%`). |
| Zero-extra-bit Hadamard (`WHT`) variants for TQT-c2 weights | **NO_GAIN** | `192` real Qwen4 expert matrices; every transform arm within `+-0.01 dB` of base; only more candidate scales (`n_cand` `4..5`) helped (`+0.22-0.26 dB`). |
| Phase-aware sampling (think `0.9` -> answer `0.6`) | **DROP** | Suite B `-16.7 pp` (`33.3%`). |
| Residual-based mixed-rate rebalancing (`rebalance.py`) on real 40L weights | **DROP** | Falsified on 40-layer `Qwen4-35B-A3B` across two independent L4 runs: exact KL `0.2408` vs `0.1798` for uniform AWQ at the same `2.625 bpw`, Suite C math `1/15`. |

## Repository layout

| Path | Content |
|---|---|
| `include/` | Portable headers: `kv_tqt.hpp` (TQT-KV formats, zero-LUT decode, sealing API), TQT-c2 ABIs and bit-exact host references, the `TQT_FORBID_GPU` guard |
| `csrc/` | CUDA: TQT-c2 encoder / decoder / fused GEMV; TQT-KV attention `tqt_kv_dual_attn.cu` (r2) and `tqt_kv_dual_attn_r3.cu` (r3, fused `LSA-32`); `kv_tqt_seal_r2.cu` (64-token sealing); the FP16 split-K baseline |
| `python/tqt/` | `spec`, `viterbi`, `kv_codec`, `kv_seal_r2`, `rebalance`, `tier_policy` |
| `tests/` | CPU suite (`pytest`); `tests/cuda/kv_tqt_test.cu` (device); `tests/gpu/` (r3 parity / bench harness) |
| `lean/` | Specifications, proofs, `VERIFICATION.md`, and transcripts |
| `metal/` | Apple M4 Metal kernels and runners (`metal/README.md`) |
| `scripts/` | `naming_audit.py`, `lean_code_hash.py`, `check_lean_statements.py`, `verify_manifest.py` |

## Quickstart

```bash
# CPU only, no CUDA SDK needed
TQT_FORBID_GPU=1 OMP_NUM_THREADS=1 python -B -m pytest -p no:cacheprovider -v tests/
python -B scripts/naming_audit.py
python -B scripts/lean_code_hash.py --check && python -B scripts/verify_manifest.py

# CUDA (sm_75 .. sm_120)
cmake -B build -DTQT_CUDA_ARCH=native && cmake --build build -j
./build/kv_tqt_test                                   # KV_TQT_TEST_OK (idle GPU)
cmake --build build --target tqt_kv_r3_parity         # QI2_R3_PARITY PASS 24/24 (idle GPU)
```

## Status of this release candidate

| Check | Result on the release host (CPU only) |
|---|---|
| `pytest tests/` | All tests pass. See `RELEASE-CHECKS.md` for counts |
| CUDA compile | Every `.cu` file compiles for `sm_89` with `nvcc 13.2 + MSVC`, and `kv_tqt_test` links |
| Device tests in this repository's form | **Not run here.** Standalone `tests/cuda/kv_tqt_test.cu` re-expresses the engine's `T1..T12` through the kernel's gather path; engine-integrated `T1..T12` passed (`L2`). The r3 harness produced `K1 / K2`. |
| Metal | Sources as verified on Apple M4 (`M1`, `M2`). |
| Lean | Kernel-checked on the original layout (`lean/VERIFICATION.md`); code hashes verified via `scripts/lean_code_hash.py --check`. |
