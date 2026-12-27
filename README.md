# Mih (`tqt`) - Zero-LUT Trellis & Lattice Quantization for LLM Weights and KV Caches

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25071077.svg)](https://doi.org/10.5281/zenodo.25071077)

> **Release `v1.0.0` (`MuThetaLabs/mih`):** Apache-2.0 zero-LUT `MIH1` reference encoder, CUDA/Metal kernels, container spec, verified benchmark receipts, and Lean `4.36.0` proofs.
> **Author:** Marco P. Tenorio-Esparza (`MuTheta Lab`, `mtenorio@mutheta.dev`, `@MuTheta_x`)
> **Paper (Zenodo DOI):** [https://doi.org/10.5281/zenodo.25071077](https://doi.org/10.5281/zenodo.25071077)

**Mih** (`tqt`) is MuTheta Lab's open-source zero-LUT weight and KV-cache quantization codec, CUDA/Metal kernel suite, and mechanized Lean `4.36.0` verification package (`24/24` core codec theorems / `65` lemmas in Paper 1, plus `190` formal `LOP3.LUT` Boolean silicon theorems in Paper 9: `112` positive proofs and `78` inversion-rejected counterexamples, `0 sorry`, `100%` `leanchecker` replayed, standard axioms only).

---

## Core Architecture

- **Zero-LUT `TQT-c2` (`MIH1`) Weights & Full `748B` Dual-Codec Pack:** Register-decoded `2.125 bpw` base bitstream (`7.97 GiB` for all `10,240` routed experts of `Qwen4-35B-A3B`) plus progressive Gaussian Lloyd-Max residual planes (`RES1..RES4-LM`), locking embeddings, attention/recurrent projections, routers, norms, shared experts, and **Native Vision (BF16)** (`visual.*`) in untouched BF16/FP16. All `40/40` MoE layers (`15,360` experts, `0` non-finite scales) of `DeepSeek-V4.1-Flash-1214 (748B)` pack into `166.11 GiB` `MIH1` (`13.104 dB` mean SQNR) + `268.95 GiB` `Q4_128` (`18.319 dB` mean SQNR) + `7.39 GiB` `DSpark` = `442.45 GiB`.
- **Proof-Carrying `LOP3.LUT` 4-Vendor Silicon Compiler (Paper 9, `11` pp, arXiv-Ready):** Compiles verified Lean `4.36.0` Boolean specifications directly to NVIDIA CUDA PTX (`19` `LOP3.LUT` SASS, `0` spills across `sm_75`/`sm_80`/`sm_86`/`sm_89`), Apple Metal MSL (`metal::bitselect`), ARM64 NEON (`vbslq_u32`), and synthesizable FPGA Verilog `LUT3`/`LUT6` RTL (`12/12` CPU tests passing).
- **Zero-LUT Multi-Shell Conway-Sloane `E8` 8D Lattice (`Mih-v5` Research Line):** Replaces 1D scalar quantization with analytical zero-LUT `E8` 8D Gosset lattice nearest-point decoding (full-width FWHT + Hessian LDLQ + radial shells, strictly **`0` lookup tables**), cutting KL divergence **`-29.8%` to `-40.0%`** vs 1D quantization across `2 / 3 / 4 bpw`.
- **Deferred-Commit `SealKV B=64` + `TQT-KV4`/`KV5` + `LSA-32 +-1` Halos:** Compresses KV caches to `3,040 B/tok` (`41.0 KiB` SMEM Viterbi) with `0`-byte speculative rollback diff and `+7.27 us` (`0 B` extra KV) neighbor-page boundary halos. Stacking calibrated damped-MGF `Splat-KV` (`beta=0.25`, `8%` salient + `16x` splats) with `TQT-KV4` reaches **`15.83x` total / `18.54x` cold KV byte compression (`93.7%` KV reduction)** on non-repeating `32K` real prose (`Qwen3-8B`), with lower PPL (`9.07` vs `10.33`) and KL (`-29.1%`) and higher Top-1 agreement than BF16 `Splat-KV`.
- **Universal `31.4x` Rate-Distortion Collapse:** Matches within `0.01 dB` (`11.03-11.04 dB` base; `29.05-29.06 dB` `RES3-LM`, `H0 = 7.99998 b/B`) across `35B` Qwen4 (BF16), `321B` GLM-5.3-Flash (FP8), `544B/552B` DeepSeek-V4.1-Flash (MXFP4), and `1.1T` Amazon-FMR/Ergo (MXFP4).

---

<!-- v1.1.0-highlights:begin -->
## What's New in v1.1.0

- **Damped-TAP Spin-Glass Cavity Quantization (`full40`, `+0 B`):** Refining all `40/40` MoE layers of `Qwen4-35B-A3B` (`MIH1 kv=6`) at the exact same **`12,582,915,072 B` (`11.72 GiB`)** container size produces a 5-step monotonic KL drop on `QuantMark fast70` (`72,743` tokens, `10` domains, same `BF16` teacher):
  - Step 2 `0.09162` -> Step 3 `0.08849` -> Step 4 `0.08603` -> Step 5 `0.08509` -> **Damped-TAP `0.08355`**
  - **`-1.82%` KL vs Step 5** and **`-8.81%` cumulative vs Step 2** at **`+0 B` overhead**
  - **`91.985%` `fast70` fidelity** (`+0.142` points vs Step 5 `91.843%`), **`89.03%` argmax rate**, **`2,135,334` TAP row wins**, `0` NaN/Inf, `slot0_max_abs_err=0.0`, `0` VRAM leak.
  - *Scope note:* Stage-1 complete. Full Stage-2 public benchmark evaluation and native `BF16` vision verification for the Damped-TAP pack remain pending.
- **Dense `3.00 bpw` Zero-LUT Trellis vs Scalar `Q3_K` (`Qwen2.5-Coder-7B`):** On a dense 7B coder model, `3.00 bpw` zero-LUT trellis + LDLQ cuts WikiText KL **`-52.95%`** versus scalar `Q3_K` (`3.44 bpw`) with **`0` SASS spills** in a smaller footprint.
  - *Scope note:* Raw smoke receipt logs `vram_leak_bytes=8519680` (not claimed as zero-leak), and full coding evaluation remains pending.
- **Codec-Independent `9B -> 4B` `BF16` LoRA Plugin (Colab L4 Stage-1 Screen):** A `85.0 MB` (`84,970,680 B`, `r=32`, `BF16`, `reload_max_abs_diff=0.0`, `0` NaN/Inf, `0` VRAM leak) adapter trained strictly on `BF16` base weights scores **`40/64 (62.50%, +4/-0 flips)`** on the Stage-1 `MATH-lighteval` + `MBPP` screen (`val KL 0.05781 [-10.7%]`, `93.8%` EOS), versus `36/64` stock `4B`, `37/64` norm-matched shuffled control (`7.15e-6`), and `36/64` `9B` teacher reference.
  - *Scope note:* Keeping plugins in `BF16` prevents redoing merges when the quant codec updates. Vision and long-horizon quality gates remain pending.

---

## Updated 4-Tier `MIH1` Pack Matrix (`Qwen4-35B-A3B`)

All tiers preserve native `BF16` vision encoders/projectors and are built for [`MuThetaLabs/haro`](https://github.com/MuThetaLabs/haro) with zero required environment variables. Do not cite speeds or public quality scores for unreleased tiers until their receipts land.

| Tier | Codec & Recipe | Routed Overlay Size | Release Status | Verified Quality & Notes |
| :--- | :--- | ---: | :--- | :--- |
| **`Lite-8GB`** | `MIH1 kv=4`, Damped-TAP | `8,556,383,232 B` (`7.97 GiB`) | **OPEN [HF PR #3](https://huggingface.co/MuThetaLabs/Qwen4-35B-A3B-Mih42/discussions/3)** (`fast70` KL `0.2250`, `79.85%` fid, byte-verified on `refs/pr/3`) | Stage-2 silicon & vision evals pending |
| **`Balanced-16GB`** | `MIH1 kv=5`, Damped-TAP | `10,569,649,152 B` (`9.84 GiB`) | **OPEN [HF PR #2](https://huggingface.co/MuThetaLabs/Qwen4-35B-A3B-Mih42/discussions/2)** (`fast70` KL `0.1363`, `87.26%` fid, byte-verified) | Stage-2 silicon & vision evals pending |
| **`Pro-24GB` (Step 5)** | `MIH1 kv=6`, Step 5 | `12,582,915,072 B` (`11.72 GiB`) | **Open in [HF PR #1](https://huggingface.co/MuThetaLabs/Qwen4-35B-A3B-Mih42/discussions/1)** | `QuantMark v1.0 = 93.51%` (`KL 0.06715`, vs `FITQ 2.0` `92.24%` @ `13.34 GiB`); `GPQA Diamond = 168/198 (84.85%)`; `AIME 2024+2025 = 52/60 (86.7%)` (`80 W` Laptop) & `53/60 (88.3%)` (`250 W` 3090); `MMMU val = 632/900 (70.2%)`; `OCRBench v1 = 872/1,000` |
| **`Pro-24GB` (`v1.1` candidate)** | `MIH1 kv=6`, Damped-TAP | `12,582,915,072 B` (`11.72 GiB`, `+0 B`) | **Stage-2 eval pending** | `QuantMark fast70` `KL 0.08355` (`-1.82%` vs Step 5, `91.985%` fid); Stage-2 public eval and vision check pending |
| **`Ultra-24GB`** | `MIH1 kv=8`, Damped-TAP | `16,609,446,912 B` (`15.47 GiB`) | **Packing on Blackwell (PR #4 next)** | Throughput and public quality evaluations pending |

---

## Credits (Apache-2.0) & Limits

### Open Credits
- **`FITQ 2.0` (`Apache-2.0`, Morrowmake):** Upstream quantization reference and prior-art baseline (`92.24%` QuantMark v1.0 at `13.34 GiB`).
- **`DFlash2`:** Speculative drafter weights used across live serving measurements.
- **`Haro Engine` (`Apache-2.0`, [`MuThetaLabs/haro`](https://github.com/MuThetaLabs/haro)):** CUDA/Metal runtime, Split-MoE offload, Splat-KV, and speculative-verification kernels.
- **`Mih` (`Apache-2.0`, [`MuThetaLabs/mih`](https://github.com/MuThetaLabs/mih)):** Zero-LUT `MIH1` weight/KV quantization codec and verification package.

### Limits & Disclosures
- **Runtime compatibility:** `MIH1` packs run on `Haro Engine`, not stock `llama.cpp`.
- **Stage-1 vs Stage-2 validation:** Damped-TAP `full40`, dense `3.00 bpw`, and `9B -> 4B` `BF16` LoRA numbers above are Stage-1 screens (not yet full Stage-2 public benchmark validations).
- **Dense `3.00 bpw` receipt caveat:** The smoke run recorded `vram_leak_bytes=8519680`; zero-leak verification is deferred to the full evaluation run.
- **Unfinished tiers:** `Lite-8GB` (`PR #3`) and `Balanced-16GB` (`PR #2`) are open HF PRs with Stage-2 silicon evals pending; `Ultra-24GB` (`kv=8`) is packing on Blackwell; no throughput or quality claims apply until published receipts pass audit.
- **Vision preservation:** Native `BF16` vision encoder and projector weights remain untouched across every `MIH1` tier.
- **License:** Apache License 2.0.
<!-- v1.1.0-highlights:end -->

---

## Latest `Mih` vs `FITQ 2.0` & Consumer-Hardware Highlights (`Qwen4-35B-A3B`)

All results use `max_tokens = 131,072`, zero hidden environment variables, and open attribution to **`FITQ 2.0 (Apache-2.0, Morrowmake)`**, **`DFlash2`**, and **`Haro Engine`**.

- **RTX 3090 24 GB (250 W cap):** `Mih` (`11.72 GiB` routed experts, `MIH1` zero-LUT) hits **`QuantMark v1.0 = 93.51%` (`KL 0.06715`)** vs **`FITQ 2.0` `92.24%` (`13.34 GiB`)**; **`64K = 339.6 tok/s`**, **`256K = 261.5 tok/s`**, **`1M = 202.3 tok/s`**, **`4M = 174.8 tok/s`** (`20.13 GiB` VRAM flat); **`64K x 8` lockstep = `526.7 agg tok/s` (`65.8/str`)**; Native Vision (BF16) preserved; **`GPQA Diamond (198) = 168/198 (84.85%)`** at `330.1 tok/s` (`Physics 83/86 [96.5%]`, `Chemistry 72/93 [77.4%]`, `Biology 13/19 [68.4%]`); **`AIME 2024+2025 (60) = 53/60 (88.3%)`** at `352.0 tok/s`.
- **80 W laptop RTX 4090 (16 GB, Split-MoE host RAM mirror):** `16 GiB 64K = 131.4 tok/s`, `12 GiB 64K = 100.3 tok/s`, `12 GiB 256K = 75.9 to 79.5 tok/s`, `8 GiB 64K = 56.4 tok/s`, `8 GiB 128K = 41.7 tok/s`; **`MATH-500 (500) = 489/500 (97.80%)`** at `168.6 tok/s`; **`AIME 2024+2025 (60) = 52/60 (86.67%)`** at `147.1 tok/s` (`16 GiB`).
- **16 GB Mac Mini M4 (Apple Metal):** `0K` to `1M` (`945,060 tok`) = `34.4` to `30.0 tok/s`, `227.1 tok/s` prefill, `~3.4 GiB` flat RSS, `0` OS swap-outs, Native Vision (BF16) preserved.
- **Official 13-Task `64K` RULER (`Qwen3-8B`, `RTX PRO 6000 Blackwell (96 GB)`, paired shared prefill):** **Two-Tier Splat-KV = `96.15%`** at `500.8 MiB` (`18.40x`) vs `KIVI 95.38%` (`2,892 MiB`), `BF16 93.85%` (`9,216 MiB`), `SnapKV 90.77%` (`1,152 MiB`), `Quest 88.78%` (`1,295 MiB`), `Splat-KV4` single-tier `41.99%` (`405 MiB`), and `StreamingLLM 0.19%` (`1,152 MiB`).

---

## Mih-v5 Preview: Zero-LUT Multi-Shell `E8` Lattice Frontier (`2 / 3 / 4 bpw`)

Full 36-layer `Qwen3-8B` evaluation comparing analytical zero-LUT multi-shell `E8` lattice quantization (strictly **`0` lookup tables**) against 1D Lloyd-Max scalar quantization and exact BF16:

| Precision Tier | Format (`0` LUTs) | Eff. `bpw` | KL vs BF16 | Delta vs 1D Baseline | Eval PPL | Top-1 Agreement | Mean H-SQNR (dB) |
| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| **Exact BF16** | Unquantized reference | `16.000` | `0.00000` | reference | `13.58` | `100.00%` | `inf` |
| **2-Bit Frontier** | `2-Shell E8` | `2.008` | **`0.47939`** | **`-29.8%`** vs 1D (`0.6827`) | `18.16` | **`73.29%`** | `19.7 dB` |
| **3-Bit Frontier** | `4-Shell E8` | `3.008` | **`0.10493`** | Near-BF16 PPL (`14.21` vs `13.58`) | `14.21` | **`87.25%`** | `25.7 dB` |
| **4-Bit Frontier** | `4-Shell E8 + CD1` | `4.008` | **`0.02863-0.02888`** | **`-40.0%`** vs 1D (`0.04772`) | `13.69` | **`92.92-93.32%`** | `31.31-31.66 dB` |

**40-Layer `Qwen4-35B-A3B` MoE Scaling Status:** On full 40-layer `Qwen4-35B-A3B` (256 experts/layer, preserving BF16 spine and **Native Vision (BF16)**), non-sequential 4-shell `E8` quantization improved WikiText-2 KL by **`-19.1%`** (`0.0884 -> 0.07153`, `97.10%` Code Top-1, `90.81%` Overall Top-1). That gap versus dense `Qwen3-8B` confirms cross-layer sequential quantization is the next required step to drop below `0.0148` KL on 256-expert MoE models.

---

## Verified measurements

All live serving measurements ran under enforced hardware caps (`250.00 W` exact Home VM RTX 3090, `80.000 W` exact `16 GB` Laptop RTX 4090, `0` OS swap-outs on `16 GB` Mac Mini M4, `125.0 W` within `150.00 W` cap on `12 GB` RTX 2060, plus `RTX PRO 6000 Blackwell 96 GB GDDR7`) and full `128K` output token limits (`max_tokens = 131,072`). Currently `3/4` consumer demo machines (Laptop RTX 4090, Home VM RTX 3090, and `12 GB` RTX 2060) are formally audited on current live builds; Apple M4 final `1M` verification is pending.

| Platform & Cap | Context & Fidelity Receipt | Throughput & Concurrency Receipt |
| :--- | :--- | :--- |
| **`16 GB` Mac Mini M4** (`0` OS swap-outs, Haro Metal) | **`2.00M` filled live** (`23.0 tok/s`, `0` swaps); `1.00M x 4` (`4.00M` agg) | **Wide Suffix-AIMD `88.62 tok/s`** (`3.12x` vs `T=1`); **Pure-Metal `C=12` (`48K` ctx, `0` bleed, `108.20` sum, `0` swaps)**; **Native Vision (BF16)** on |
| **RTX 3090 `24 GB`** (`250.00 W` exact, `0` breaches, Haro CUDA) | **`3.00M` pure VRAM** (`OOM` @ `3.25M`); **`4.00M` Splat-Tree `147.9 tok/s`** (`13.88 GiB` VRAM); **`8.00M`** (KV pages in host RAM, `119.9 tok/s`); `--lop3-kv-scorer 1` (`0` spills/`149` kernels, `512/512` OFF parity) cuts `4M` QSA scan `3.29x` (`786 -> 239 us`, flat `1.37x` `64K..4M`) & lifts `256K` decode **`262.33 tok/s` (`+7.7%`)**; **Native Vision (BF16)** active | **Pure-VRAM Multi-Serve Ceiling:** **`C=181`** (`4K`/slot, `0` bleed, `189.3` agg; `OOM` at `C=182`), batch **`C=80-96` `635.9-644.0` agg**; `1B` Barnes-Hut `650.67x`; **`1.20x-1.246x` bit-exact cold prefill**; `180.0x` **Tiered KV Paging** |
| **RTX 2060 `12 GB`** (`125.0 W` enforced `<= 150.0 W`, `0` cell swaps) | **`2.00M` live with `144 MiB` Coda cache (`+28.21%`: `58.62 -> 75.16 tok/s`, `100%` EOS)**; `Splat-KV ON` deterministic cure **`512/512` (`9,708/9,708` exact tokens)**; **Native Vision (BF16)** active | Turing `1B` `LOP3.LUT` page scan `0.0742 ms` (`568.96x` vs flat FP16 estimate); `260.5 tok/s` wide refactor |
| **Laptop RTX 4090 `16 GB`** (`80.000 W` exact, `0` spillover) | **`1.00M` (`62.7 tok/s`) & `4.00M` Splat-Tree (`37.8 tok/s`)**; **`Native Vision (BF16)`** on (`2,053 MiB` free) | **`248.6 tok/s` novel (`512/512` exact)**; **`1,234.0 tok/s` wide edit (`15.43 tok/s/W`)**; **`C=16` pure VRAM**; `0.24-0.34 s` warm resume |
| **`RTX PRO 6000 Blackwell 96 GB GDDR7`** (`sm_120`, 100% VRAM) | **`8.39M` engine context** (`11.2K` pf); repeat-stable speculative decode exact against plain greedy decoding on `12/12` probes of `512` tokens | **`571.0` / `453.0` tok/s speculative decode** (`MIH1 Base` / `Mih-4.1 Daily`); **`5,723` Peak-250**; **`C=256` (`0` bleed)** / **`C=64` `808.6` agg** |

### Standalone NVIDIA L4 (`sm_89`) CUDA Kernel Suite (`0` Spills in SASS, `Vision: NOT_RUN`)

These standalone CUDA microbenchmarks evaluate individual zero-spill (`0` `LDL`/`STL`) codec, paging, and scheduling kernels without model vision passes (`Vision: NOT_RUN`; full vision runs stay on the live serving tiers above):

- **Bounded-depth `O(log_16 L)` `64K -> 1B` synthetic surrogate (`<= 6` hops):** `2.588 -> 2.599 ms` (`1.0151x` flatness across `15,625x` growth, `2.503 ms` calibrated MoE step, scan `0.0543 -> 0.1055 ms`, `3..6` exact hops, `0%` false-negative page pruning, `0 B` VRAM leak, flat through `0-16 MiB` PCIe miss `2.595-2.633 ms`, `1.062x` at `32 MiB`, `2.099x` cliff at `64 MiB` `5.522 ms` -> `4.167x` at `128 MiB`).
- **`Haro-Pinball` synthetic `40L` wavefront surrogate:** Synthetic spin-wait HoL cut `1.160x` (`C=1`), `7.763x` (`C=8`), `7.805x` (`C=32`), and `7.796x` (`C=64`: `0.589 vs 4.605 ms`, `1.028x` L4 makespan), `4.0x` `__match_any_sync` coalescing, `0-ULP` parity, `0 B` leak.
- **KV, MLA, and trellis codecs:** Fused `K5/V3 + folded WHT` (`+6.09 dB` SQNR, `2.274x` vs FP16 / `2.485x` vs `K8/V4` at `4M`, `0/256` diffs); block-striped `576`-dim MLA (`7.38x` `B=16`, `14.91x` `B=32`, `29.56x` `B=64`, `0-ULP`); `DEFECT KV` (`3.98 bpw`, `7.814x` MSE cut, `206.2 GB/s`); signed trellis (`99.49%` neg-dot MSE cut, `0 B` LUT); `C=256` Ping-Pong (`2.398x` at `K=16`, `0 B` leak).
- **Parallel recurrence, tree verification, CoW swarm, and virtual PTE:** `ParaTTT` (`1.58x` at `C=64`, `0` NaN / `1,024` chunks); `MZE Tree` (`2.28x` at `B=4`, constant-time Splat-KV rollback); `NSP-Swarm K=16` CoW (`13.0x` exact VRAM cut: `1.31 MB` vs `17.04 MB`, `0` bleed, `0.0` score diff, `LOP3.LUT 0x10` exact; synthetic micro-scale early-stop `96.63` vs `95.98 us` = `0.993x`); `64 KiB` Virtual `PTE-Tuning` (`32` tenants, `1,000` switches, `48.713 us` avg switch+dispatch, `0-ULP` identity exact, `0` bleed, `0` base mutation, `360,448x` clone savings, `12.27%` GEMV indirection overhead `14.37 vs 12.80 us`).

---

## Public benchmark quality

Public quality evaluation uses matched decoding protocols (`greedy`, `128K` output cap `max_tokens = 131,072`). On `250.00 W` RTX 3090 with Native Vision (BF16), `Qwen4-35B-A3B` reaches full `MMMU` val `70.2%` (`632/900`) and full `OCRBench v1` `872/1,000` (matched BF16 reference runs remain tracked in the benchmark archive).

## Reproducibility and hardware envelope

All local GPU runs enforce explicit power limits (`250.00 W` Home VM RTX 3090, `80.000 W` Laptop RTX 4090, `125.0 W <= 150.0 W` RTX 2060), `0` OS swap-outs on Apple M4, and default `max_tokens = 131,072`.

---

## Provenance and notice

- **Negative results:** Block-64 Walsh-Hadamard / `RHT64` residual rotations (`+0.00 dB` SQNR, worse Vision KL -> dropped), `64 KiB` Metal LUT codebooks (`-21%..-38%` streaming regression vs zero-LUT ALU -> dropped), blind `+0.30` MoE router boosts (`p=1.0` placebo failure -> dropped; used strictly for zero-distortion VRAM pinning).
- **Companion ecosystem:** [`MuThetaLabs/haro`](https://github.com/MuThetaLabs/haro) (Haro Engine CUDA/Metal runtime and speculative-verification kernels paired with openly credited `DFlash2` drafter weights), live Paper 5 v2 (`Splat-KV`: [`https://doi.org/10.5281/zenodo.25171220`](https://doi.org/10.5281/zenodo.25171220)), and staged Paper 9 `v1.1` (*Mechanized Lean 4 Specifications for Zero-VRAM GPU Bitwise Kernels and Synthesizable LUT3 RTL*, `15` pp, arXiv-ready).
- **Prior art:** Built directly upon Dao AI Lab `SealKV` (`arXiv:2612.02036`), `tqLLM`, `QTIP`, `StreamingLLM`, `TensorLean` (`arXiv:2612.05654`), `S-Code` (`arXiv:2612.07455`), `FastKernels` (`arXiv:2605.23215`), `Flash-GDN2` (`arXiv:2612.14177`), Conway & Sloane `E8` fast lattice decoding, `TileKV`, `RadixArk DFlash2`, `Strata`, `llama.cpp / ggml`, `BasinKV`, and `vLLM`.
- **License:** Apache License 2.0.

---

## Citation

```bibtex
@misc{tenorio2026mih1tqt,
  title        = {MIH1 and TQT: Zero-LUT Trellis Quantization with Mechanized Lean 4 Verification Across 35B to 1.1T MoE Models},
  author       = {Tenorio-Esparza, Marco P.},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25071077},
  url          = {https://doi.org/10.5281/zenodo.25071077}
}
```
