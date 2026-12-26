# Provenance & Clean-Room Lineage (`MuThetaLabs/mih`)

This document records the origin, formal verification boundaries, and third-party attributions for **`MuThetaLabs/mih`** (`Mih / tqt` zero-LUT codec, CUDA/Metal kernels, 4-vendor `LOP3.LUT` compiler SDK, and mechanized Lean `4.36.0` proof suites).

## 1. Original Contributions in Mih

- **Zero-LUT `TQT-c2` (`MIH1`) Progressive Container & `Q4_128` Dual-Codec Packing:** Register-only ALU trellis decoding (`0` lookup tables), finite-scale clamping, BF16 spine/vision preservation, and full `40/40`-layer (`15,360`-expert) `DeepSeek-V4.1-Flash (748B)` dual-codec packing (`442.45 GiB`, `0` non-finite scales).
- **Mechanized Lean `4.36.0` Verification (`214` Theorems Across Papers 1 & 9):** `24` core codec theorems (`65` lemmas) plus `190` proof-carrying `LOP3.LUT` silicon theorems (`112` positive proofs and `78` inversion-rejected counterexamples, `0 sorry`, standard axioms only, `100%` `leanchecker` replayed).
- **Four-Vendor Proof-Carrying `LOP3.LUT` Compiler SDK:** Single verified compiler lowering Boolean truth tables to zero-spill NVIDIA CUDA PTX (`19` `LOP3.LUT` SASS across `sm_75`/`sm_80`/`sm_86`/`sm_89`), Apple Metal MSL (`metal::bitselect`), ARM64 NEON (`vbslq_u32`), and synthesizable FPGA Verilog `LUT3`/`LUT6` (`256/256` exact, `12/12` CPU tests).
- **Zero-LUT Multi-Shell `E8` Lattice & KV Codec Kernels:** Analytical Gosset `E8` nearest-point decoding, deferred-commit `SealKV B=64` SMEM Viterbi (`41.0 KiB`), fused `K5/V3 + folded WHT`, `DEFECT KV`, signed-scale trellis floor, and `64 KiB` Virtual `PTE-Tuning`.

## 2. Upstream Attributions & License Compatibility

`MuThetaLabs/mih` is released under the **Apache License 2.0** (`LICENSE`), compatible with all credited upstream MIT, BSD, and Apache-2.0 foundations:

| Upstream Project | License | Role in Mih Lineage |
| :--- | :--- | :--- |
| `FITQ 2.0` (`Morrowmake`) | Apache-2.0 | Weight quantization, Hadamard rotation, and two-sided Kronecker LDLQ baseline & comparison reference |
| `DFlash2` | Open weights / Research | External drafter weights evaluated alongside Haro Engine speculative verification kernels |
| `Strata` (`Niko1221` & contributors) | MIT | Historical CUDA scaffold from which standalone `tqt` TQT-KV sealing kernels were extracted; MIT credit retained in `NOTICE` |
| `llama.cpp` / `ggml` | MIT | Metal kernel benchmarking and quantization format ecosystem reference |
| `vLLM` | Apache-2.0 | PagedAttention KV block layout reference (Kwon et al., SOSP 2023) |
| `FlashAttention` | BSD-3-Clause / Research | IO-aware exact attention tiling and online softmax formulation (Dao et al., 2022/2024) |
| `Barnes-Hut` | Research | Hierarchical O(log N) spatial summarization (Barnes & Hut, Nature 1986) |
| `Lean 4` & `TensorLean` | Apache-2.0 | Lean `4.36.0` kernel checker (Moura & Ullrich, 2021) and PTX opcode modeling (`arXiv:2612.05654`) |
| `SealKV`, `tqLLM`, `QTIP`, `StreamingLLM` | Apache-2.0 / Research | Open-block trellis sealing (`arXiv:2612.02036`), 4-bit TQT layout/hash constants, computed-codebook trellis quantization, and FP16 attention sinks |
| `Qwen3` / `Qwen4` & `DeepSeek` | Apache-2.0 / MIT | Open-weight sparse MoE and MLA model families evaluated and packed |

## 3. Clean-Room Release Hygiene

- **No bundled weights or private assets:** Zero model weights, checkpoints, caches, credentials, customer names, local paths, or private network addresses ship inside `MuThetaLabs/mih`.
- **Frozen live baseline preserved:** The already-pushed `v0.2.0` release checkout stays untouched until Marco reviews and pushes the next release manually (`Human-Only Publish`).
- **Naming boundary:** All new headers, kernels, CLI flags, and docs use `mih` / `tqt` / `haro` namespaces; upstream credits remain isolated in `NOTICE`, `PROVENANCE.md`, and README acknowledgments.
