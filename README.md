# Mih (`tqt`) — table-free trellis quantization for LLM weights and KV caches

**Mih** is MuTheta Lab's open-source quantization codec and kernel suite (`MuThetaLabs/mih`), implemented as the `tqt` Python package, CUDA and Apple Metal kernels, and Lean 4.36.0 proofs.

TQT is a family of register-decoded trellis codes: no lookup table is read on the GPU or Mac at decode time. It has two uses:
- **TQT-c2** weights, at 2.125 / 2.625 / 3.125 / 4.125 bits per weight;
- **TQT-KV** KV caches, at 2.125 or 2.625 bits per value, with SealKV-style 64-token open-block sealing.

Licence: Apache-2.0 (`LICENSE`, `NOTICE`, `LICENSE-NOTICE.md`).

## Prior art (read this first)

TQT builds directly on the work below. The ideas listed are theirs.

| Work | What TQT takes from it |
|---|---|
| **SealKV** — Lijie Yang, Tri Dao, Ravi Netravali, Rajarshi Saha, Muhammed Fatih Balin (Dec 2026, `arXiv:2612.02036`) | Online trellis-coded KV compression, **open-block sealing** and CPTC. TQT-KV's 64-token sealing follows SealKV |
| **tqLLM** — David Y. Tan and contributors (Apache-2.0, `github.com/turbo-tan/tqllm` @ `559f40f`); **TQV-12 / TQT** — Scoobylolo | The 4-bit TQT block layout and the `c2` hash-mixing constants |
| **QTIP** — Tseng, Sun, Hou, De Sa (NeurIPS 2024) | Computed-codebook trellis quantization (`3INST` / `1MAD`) |
| **StreamingLLM** — Xiao et al. (2023 / ICLR 2024, `arXiv:2309.17453`) | Attention sinks: TQT-KV keeps cells 0–63 in FP16 |
| **TensorLean** — Qiang, Yang, Rong, Gu (`arXiv:2612.05654`, Apache-2.0) | The Lean 4 PTX opcode model |
| **Strata** (MIT), **llama.cpp / ggml** (MIT), **BasinKV**, **vLLM** (PagedAttention) | The serving engine that hosted the TQT-KV kernels, baselines, and the paged KV layout |

## What is new here

Each item names where it lives and what verified it.

| Contribution | Where | Evidence |
|---|---|---|
| Zero-LUT ALU trellis decode (4-window ILP, `add.rn.f16x2`) with TQT-CLAMP-1 (`scale <= 0x7BFF`): no NaN or Inf from any scale word | `include/kv_tqt.hpp`, `csrc/tqt_kv_dual_attn_r3.cu`, `metal/` | Bit-exact vs the host reference on CUDA and Metal (receipts below) |
| 41.0 KiB nibble-packed Viterbi back-pointers (`s_bp[64][512]`, below the 48 KiB default shared-memory carve-out) | `csrc/kv_tqt_seal_r2.cu` | With the 64-token staging, removes the per-token encode cost: 237.6 → 252.8 tok/s on the RTX 3090 RealBench (receipt V1) |
| Per-64-token FP16 mean centering of K and V (`k_mu` / `v_mu`) before coding | `csrc/kv_tqt_seal_r2.cu`, `python/tqt/kv_seal_r2.py` | +9.77 dB SQNR on DC-biased K/V on the RTX 3090 (V1); +10.0 dB (kv4) and +9.9 dB (kv5) in the CPU reference (`tests/test_tqt_kv_r2_cpu.py`) |
| Rewind hydration with stage-half block tags: a rewind re-reads exact FP16 rows when they are still staged, the lossless sink for block 0, and decoded rows only when the stage moved on | `csrc/kv_tqt_seal_r2.cu` | Device tests T10–T12 on an RTX 4090 Laptop (L2) |
| Exact conversation-cache park / restore of a TQT-KV session | Engine integration (not in this repository) | 256K `COMPARE_EXACT` vs a cold read (L2); 21/21 `COMPARE_EXACT` for the SealKV path (L1) |
| Lean 4.36.0 + Mathlib proofs of the decode specification and the fused-GEMV duality: 0 `sorry`, 0 custom axioms | `lean/` | `lean/VERIFICATION.md`: kernel-checked build transcript, 24/24 stated theorems on `[propext, Classical.choice, Quot.sound]` |

## Verified receipts (as of 2026-12-07)

Every row names its hardware, power cap and source. "Engine" rows ran TQT-KV inside a full serving engine (Strata fork) on Qwen4-35B-A3B; that engine is not part of this repository.

### TQT-KV in a serving engine

| ID | Hardware | Result |
|---|---|---|
| **V1** | RTX 3090 24 GB, 250.00 W cap; UD-Q3_K_XL | **`--kv tqt_kv4`** (2.125 bpw + 0.25 bpw `mu`). **1M YaRN context fully in VRAM** (23.27 GiB peak, 433 MiB free, all 10,240 experts resident): 1/1 needle **verbatim exact at 749,990 tokens**, 43.5 tok/s decode. At 256K and 512K: 2/3 needles verbatim. The third (85 % depth) was a safety refusal that quoted the needle's surrounding text. 41-task RealBench: A 85.0 %, B 50.0 %, C 100 %, 0 % repeat loop, 100 % JSON, **252.8 tok/s** (2.44× llama.cpp b12969 at 103.8 tok/s; **FIX** against the engine's SealKV q3 default at 260.0 tok/s, which scored 95.0 % on A) |
| **V2** | RTX 3090, 250.00 W; UD-Q3_K_XL | **25 × 256K sessions** (6.30M tokens; 24 parked in host RAM + 1 live, 0 evictions while climbing), **1,012.92 MiB per parked 256K session**. Host-RAM → VRAM swap-in 62.6–64.8 ms DMA, 321.5–789.2 ms end-to-end TTFT. 0 cross-session bleed in 8 swap-in probes. Recall after swap-in: verbatim at 15 % depth; 25/26 characters at 50 % depth. RealBench: A 85.0 %, **B 83.3 %**, C 100 %, 252.0 tok/s |
| **V3** | RTX 3090 24 GB, 250.00 W cap; 64 GB host RAM; UD-Q3_K_XL | **Active concurrent VRAM:** `64K`/`128K`/`256K`/`512K` at `B=8` (`256K B=8` = 2.023M full-fill active tokens, 42.0 tok/s agg); `1M B=4` (52.6 tok/s agg); `1M B=1 --kv-grow` (116.3 tok/s, −3.19 GiB VRAM). **Warm RAM-parked hot-swap (labeled separately from active batch):** `58 × 64K` (3.69M, 25.4 ms DMA), `37 × 128K` (4.70M, 40 ms DMA), `25 × 256K` (6.30M, 63 ms DMA), `12 × 512K` (6.05M, 129 ms DMA), `7 × 1M` (7.00M, 242–245 ms DMA @ 17.4 GB/s, 2/2 verbatim recall, 0 bleed) |
| **L1** | RTX 4090 Laptop 16 GB, 80.00 W; UD-IQ2_XXS; SealKV q3 | Conversation-cache exactness: cache vs reread `COMPARE_EXACT` 6/6, restore vs cold read 9/9, determinism 6/6 (**21/21**). 256K snapshot 1,884,529,872 B. RealBench KEEP: A 80.0 %, B 66.7 %, C 100 %, 179.7 tok/s |
| **L2** | RTX 4090 Laptop, 80.00 W; UD-IQ2_XXS; **`tqt_kv4`** (initial build) | Device tests: sealing T1–T12 PASS; park / restore G0–G9 PASS. Live: `COMPARE_EXACT` up to 256K; **256K snapshot 1,447,927,632 B (−23 % vs L1)**. Initial RealBench **DROP** (A 90.0 %, B 33.3 % with 16.7 % loop, 167.7 tok/s); superseded by L3 |
| **L3** | RTX 4090 Laptop 16 GB, 80.00 W cap; UD-IQ2_XXS; **`tqt_kv4`** (fixed build) | **41-task RealBench KEEP: 36/41 (87.8 %)** — Suite A 85.0 %, **Suite B 66.7 % (+33.3 pp vs L2)**, **0 % repeat loops**, 100 % JSON, Suite C 100 %, 177.1 tok/s. `COMPARE_EXACT` 10/10; **17 × 256K** warm RAM-parked sessions (all < 450 ms restore, 10/10 exact restore, 0 cross-session bleed; max GPU temp 81 °C, 0 thermal throttle) |
| **V4** | RTX 3090 24 GB, 250.00 W cap (0 Xids); UD-Q3_K_XL; **`tqt_kv4`** + `DFlash2` / Dec 7 MTP + `--ple-io ram` | **`4 × 256K` (`1.003M` tok) live SSE (`max_tokens=131,072`):** **`227.38 tok/s`** (`B=1` Ping-Pong VV, 4/4 needles, 0 bleed, 100 % hidden DMA) and **`252.38 tok/s`** (`B=2` Triple-Slot Active VV); `0K..256K` geomean **`341.93 tok/s`** (`395.83 tok/s` `256K` code edit); `236K` cold prefill **`2,246 tok/s`** (`STRATA_PREFILL_LAYER_MAJOR=1`). Honest trade-off: `DFlash2 b=8` dropped Suite B to `16.7 %` (`16.7 %` loops) due to `T=8` verify drift; `b=6` recovered `0 %` loops (`50.0 %` B, `313.3 tok/s`), and Dec 7 MTP lifted `0K..256K` `+25.0 %` (`292.85 tok/s`, `37/41`, `0 %` loops) |
| **L4** | RTX 4090 Laptop 16 GB, 80.00 W cap (0 thermal latches); UD-IQ2_XXS; **`tqt_kv4`** + `DFlash2 b=6` + 2-slot VV | **41-task RealBench KEEP: 36/41 (87.8 %)** at **`227.3 tok/s`** (`+28.3 %` vs L3; `b=8` `90.0 %` A at `235.4 tok/s`), **`10,240/10,240` (100 %) resident experts** in 2-slot VV (`664 MiB` free), live **`2 × 256K` (`507.8K` tok) SSE `124.95 tok/s`** (`2/2` needles, `0` bleed, `99.999 %` hidden DMA); zero-loss fused prefill lifted cold prefill **`4.95×–7.69×`** (`1,754.3 tok/s` at `8K`, `1,552.3 tok/s` at `256K`) |

### TQT-KV attention kernels and 40-layer end-to-end SealKV centering

| ID | Hardware | Result |
|---|---|---|
| **K1** | NVIDIA L4, 72.00 W (two runs) | r3 fused kernel (`csrc/tqt_kv_dual_attn_r3.cu`): parity **24/24** both runs. vs FP16 split-K FlashDecoding: **3.06× / 3.05×** at 65K (`kv4`); 2.58× / 2.75× at 256K (`kv4`); 2.39× / 2.47× at 256K with fused LSA-32 (`kv5`). 168 registers, 0 prepass kernels |
| **K2** | RTX 3090, 250.00 W | r3 parity 24/24; at 256K vs FP16 split-K: **1.46×** (`kv4`, 482.8 µs), 1.44× (`kv5`), 1.29× with fused LSA-32 |
| **K3** | NVIDIA L4, 72.00 W; `Qwen4-35B-A3B` 40L (10 QSA layers, `4K` context) | **Full-40L compounding logit KL (`sealkv_b64_tqt_kv4`):** cut E2E KL **`1.72×`** (`0.2315 → 0.1349`), p95 KL **`2.20×`** (`1.032 → 0.469`), and lifted Top-1 agreement **`+4.30 pp`** (`90.23 % → 94.53 %`), clearly beating `B=32` (`0.2704` KL) end-to-end. Negative finding: `sealkv_b32_tqt_kv3` (`3.625 bpw`) did **not** beat unsealed `base_tqt_kv4` (`4.125 bpw`) end-to-end (`0.2575` vs `0.2315` KL) |
| **M1** | Apple M4 16 GB (Metal) | `metal/tqt_kv_metal.metal`: parity on all cases; 1.14× vs split-K FP16 (`kv4`, 4K–64K), 1.05–1.07× with LSA-32 |

### TQT-c2 / Mih zero-GGUF weights: 35B to 1.1T scaling and Apple M4

| ID | Hardware / Model | Result |
|---|---|---|
| **W1** | NVIDIA L4, 72.00 W; `Qwen4-35B-A3B` full 40L zero-GGUF **`TQT-2.625+RES3`** (`MIH-3.8`, multi-domain rare-expert `AWQ alpha=0.5`) | **Exact full-vocab KL `0.030345`** (**`−40.8 %` vs `4.33 bpw` `UD-IQ4_XS` `0.051248`**), Top-1 **`93.803 %`**, WT2 **`9.6717`** (`+0.26 %` vs BF16 `9.6468`), Code **`1.7599`** (ties BF16 `1.7593`), held-out `code KL = 0.00247`, `math KL = 0.01092`; live 41-task RealBench (`max_tokens=131,072`) passed **`15/15` (100 %) Suite C math** and `8/10` `suite_a_0_9` *(remaining tasks completing)* |
| **S1** | NVIDIA L4; **`DeepSeek-V4.1-Flash` (`552B`, MXFP4)**, 4 layers (`L00/L14/L26/L39`, 1,536 experts, zero GGUF) | **`10/10` gates PASS:** `TQT-2.125 = 11.032 dB`, `TQT-2.625 = 13.9913 dB`, `TQT26+RES3-LM = 29.051 dB` (`+0.385 dB` vs uniform), `0` non-finite scales, `tqt_2p625 H0 = 7.99998 b/byte` |
| **S2** | NVIDIA L4; **`Amazon-FMR/Ergo` (`1.1T`, MXFP4 ReLU²)**, 4 layers (`L01/L20/L43/L63`, 1,024 experts, zero GGUF) | **`10/10` gates PASS:** `TQT-2.125 = 11.0398 dB`, `TQT-2.625 = 14.0026 dB`, `TQT26+RES3-LM = 29.057 dB` (`+0.387 dB` vs uniform), `0` non-finite scales, `tqt_2p625 H0 = 7.99997 b/byte` *(matches `Qwen4-35B` BF16 `11.033 / 13.992 dB` across `31.4×` parameter scale)* |
| **M2** | Apple M4 16 GB | `metal/tqt_metal.metal`: decode **0 bitdiff** (`KV` = 4, 5, 6, 8; `rot` 0 and 1). Real Qwen4 layer-0 expert-0 weights: 14.206 dB SQNR (`KV=5`, 171.67 Gweight/s), 11.210 dB (`KV=4`, 174.00 Gweight/s), 0 bitdiff |
| **M3** | Apple M4 16 GB | Full-size 40-layer decode step + 256K TQT-KV (allocated and run with Metal; a capacity benchmark): 8.94 GiB resident (`kv4`) / 11.03 GiB (`kv5`), **0 swap-outs**, 16.4 / 16.2 tok/s at 256K |
| **M4** | Apple M4 16 GB; UD-IQ2_XXS | Custom Metal engine: 41-task RealBench **35/41** (A 85.0 %, B 50.0 %, C 100 %), 32.0 tok/s. 256K context: 3/3 needles verbatim at 19.26 tok/s, 0 swap-outs |
| **M5** | Apple M4 16 GB (Mac Mini); UD-IQ2_XXS; **`tqt_kv5`** (2.625 bpw) + `--cache-ram 0` | **41-task RealBench KEEP: 36/41 (87.8 %)** — Suite A **90.0 % (+10.0 pp vs stock)**, Suite B 50.0 %, Suite C 100 %, −11.7 % thinking tokens, 29.9 tok/s, 3.24× smaller Metal KV, **0 total swap-outs** (down from 667,160 on stock). Long-context sweep (`128K`–`384K`, 5/5 arms): **3/3 verbatim exact up to 384K** (17.2 tok/s decode, 171.7 tok/s prefill, **0 swap-outs**; `512K` reached 79 % / 350K tokens at 0 swap-outs before 7,200 s client timeout) |
| **M6** | Base `$599` Apple M4 16 GB (Mac Mini); Metal `tqt_kv4` + `SealKV` mean centering + native on-disk `draft-mtp` | **Live `4 × 256K` (`944K` tok) concurrent SSE (`max_tokens=131,072`):** `8/8` (100 %) deep needles, `0` bleed, `1.93 GB/s` `F_NOCACHE + APPLE_LZ4` NVMe restore (`656.6 ms` avg), `0` OS swap-outs. **`SealKV` mean centering** lifted `tqt_kv4` out of `DROP` (`16.7 % → 50.0 %` Suite B, `0 %` loops, `0` swaps). Adding native on-disk `--spec-type draft-mtp` + `--ctx-checkpoints 0 --cache-ram 0` reached **`38.4 tok/s`** (`1.26×` vs M5) at strictly **`0` OS swap-outs** (down from `19,828`) |

Earlier receipts, from the r1 release notes and not re-checked in this pass:
- GPU Viterbi encoder: 1.21 Tera-edge/s.
- Fused GEMV: 2,528 Gweight/s on the RTX 3090.
- All 40 layers of Qwen4-35B-A3B encoded at 2.625 bpw in 33.7 min on an L4: 13.99 dB; Suite A 14/20; Suite C 7/15.

### Lean

`lean/`: Lean `4.36.0` + Mathlib `v4.36.0`, `lake build` exit 0. The two specification files hold 65 theorems (42 + 23); none uses `sorry`, `admit`, `native_decide` or `bv_decide`. The 24 stated headline theorems depend only on `propext`, `Quot.sound` and `Classical.choice`. Details and the build transcript are in `lean/VERIFICATION.md`.

## Dropped or not shippable

| Item | Verdict | Why |
|---|---|---|
| TQT-KV `kv5` (2.625 bpw) on CUDA RTX 3090 | DROP | Dominated by `kv4` on RTX 3090: A 75.0 %, 238.3 tok/s (V1). On Apple M4 Metal, `tqt_kv5` earned **KEEP** (36/41, 0 swap-outs, M5) while `tqt_kv4` dropped on Suite B (16.7 %) |
| Zero-extra-bit Hadamard (WHT) variants for TQT-c2 weights | NO_GAIN | 192 real Qwen4 expert matrices; every transform arm within ±0.01 dB of the base; only more candidate scales (`n_cand` 4–5) helped, +0.22–0.26 dB |
| Phase-aware sampling (think 0.9 → answer 0.6) | DROP | Suite B −16.7 pp (33.3 %) |
| Residual-based mixed-rate rebalancing (`rebalance.py`) on real 40L weights | DROP | Falsified on 40-layer Qwen4-35B-A3B across two independent L4 runs: exact KL 0.2408 vs 0.1798 for uniform AWQ at the same 2.625 bpw, Suite C math 1/15 |

## Repository layout

| Path | Content |
|---|---|
| `include/` | Portable headers: `kv_tqt.hpp` (TQT-KV formats, zero-LUT decode, sealing API), TQT-c2 ABIs and bit-exact host references, the `TQT_FORBID_GPU` guard |
| `csrc/` | CUDA: TQT-c2 encoder / decoder / fused GEMV; TQT-KV attention `tqt_kv_dual_attn.cu` (r2) and `tqt_kv_dual_attn_r3.cu` (r3, fused LSA-32); `kv_tqt_seal_r2.cu` (64-token sealing); the FP16 split-K baseline |
| `python/tqt/` | `spec`, `viterbi`, `kv_codec`, `kv_seal_r2`, `rebalance`, `tier_policy` |
| `tests/` | CPU suite (`pytest`); `tests/cuda/kv_tqt_test.cu` (device); `tests/gpu/` (r3 parity / bench harness) |
| `lean/` | Specifications, proofs, `VERIFICATION.md` and transcripts |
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
| `pytest tests/` | All tests pass. See `RELEASE-CHECKS.md` for the counts |
| CUDA compile | Every `.cu` file compiles for `sm_89` with nvcc 13.2 + MSVC, and `kv_tqt_test` links |
| Device tests in this repository's form | **Not run here.** The standalone `tests/cuda/kv_tqt_test.cu` re-expresses the engine's T1–T12 through the kernel's own gather path; the engine-integrated T1–T12 passed (L2). The r3 harness is the one that produced K1 / K2 |
| Metal | Sources as verified on the M4 (M1, M2). Not re-run for this repository: the Mac was offline |
| Lean | Kernel-checked on the original layout (`lean/VERIFICATION.md`); not rebuilt in this layout |
