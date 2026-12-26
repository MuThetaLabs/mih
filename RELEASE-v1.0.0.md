# Mih v1.0.0 (`MuThetaLabs/mih`)

**Mih v1.0.0** is an Apache-2.0 sub-3-bit Mixture-of-Experts (MoE) quantization toolchain and codec specification built for zero-LUT register decoding inside [`MuThetaLabs/haro`](https://github.com/MuThetaLabs/haro) (`Haro Engine`). It packs all `10,240` routed experts of `Qwen4-35B-A3B` into **`11.72 GiB`** (`MIH1` `kv=6` zero-LUT routed experts, `Q8_0` dense trunk, BF16 spine and vision projector intact) so `64K` to `4M` context runs on consumer `8-24 GB` GPUs and `16 GB` Apple Silicon with zero OS swap-outs.

---

## Release Highlights

- **`MIH1` zero-LUT codec (`11.72 GiB` routed experts, `2.125 bpw` base bitstream):** Register-decoded directly in CUDA (`sm_75/sm_86/sm_89/sm_120`) and Apple Metal without shared-memory lookup tables or dequantize-to-FP16 scratchpads.
- **Step-5 fidelity ladder (`70/70` `QuantMark v1.0` on `Qwen4-35B-A3B`, `250 W` RTX 3090):**
  - `FITQ 2.0` (`Apache-2.0`, Morrowmake, `13.34 GiB`): `92.24%`
  - `MIH1` base (`11.72 GiB`): `92.82%`
  - `MIH1` Step 3: `93.18%`
  - `MIH1` Step 4: `93.46%`
  - **`MIH1` Step 5 (`11.72 GiB`): `93.51%` (`KL 0.06715`)**
- **Native Vision (BF16) preserved:** Vision encoder and projector stay in BF16 across all hardware tiers (`MMMU 70.2% [632/900]`, `OCRBench v1 872/1,000`, `0` steady CUDA-graph recaptures on `250 W` RTX 3090).
- **Verified consumer-hardware public benchmarks (`Qwen4-35B-A3B`, greedy, thinking off, `131,072` max output tokens):**
  - **RTX 3090 `24 GB` (`250 W` cap):** **`GPQA Diamond 168/198 (84.85%)`** at `330.1 tok/s` (`Physics 83/86 [96.5%]`, `Chemistry 72/93 [77.4%]`, `Biology 13/19 [68.4%]`), **`AIME 2024+2025 53/60 (88.3%)`** at `352.0 tok/s`, and `64K: 339.6` / `256K: 261.5` / `1M: 202.3` / `4M: 174.8 tok/s` (`20.13 GiB` VRAM flat).
  - **Laptop RTX 4090 `16 GB` (`80 W` cap, Split-MoE host-RAM mirror):** **`MATH-500 489/500 (97.80%)`** at `168.6 tok/s`, **`AIME 2024+2025 52/60 (86.67%)`** at `147.1 tok/s` (`16 GiB`), and `16 GiB 64K: 131.4` / `12 GiB 64K: 100.3` / `8 GiB 64K: 56.4 tok/s`.
  - **Mac Mini M4 `16 GB` (Apple Metal):** `0K` to `945,060` tokens (`~1M`) at `34.4` to `30.0 tok/s` flat (`227.1 tok/s` prefill, `~3.2-3.5 GiB` RSS, `0` OS swap-outs).
  - **Paired `64K` 13-task `RULER` (`Qwen3-8B`, `52` prompts, `RTX PRO 6000 96 GB`):** Two-Tier `Splat-KV` **`96.15%`** at `500.8 MiB` (`18.40x` smaller vs BF16 `93.85%` at `9,216 MiB`).

---

## Reproduction Notes

```bash
haro-server \
  --model /path/to/qwen4-35b-a3b.mih1 \
  --vision /path/to/mmproj-bf16.bin \
  --draft-vxdf /path/to/qwen4_dflash2_5l.vxdf \
  --ctx-size 1048576 \
  --host 127.0.0.1 \
  --port 8080
```

Zero hidden environment variables required: proven kernels, KV settings, and drafter defaults enable automatically from the detected VRAM tier (`131,072` max output tokens). Optional CLI overrides remain available.

- Log GPU power limits at `1 Hz` NVML (`250.00 W` RTX 3090; `80.000 W` laptop RTX 4090) and OS swap counters (`vm_stat`/`sysctl`) on macOS.
- Use `131,072` max output tokens so reasoning and tool calls do not truncate.
- On `8 GiB` and `12 GiB` tiers, pass `--cnd-mirror-fmt q8` when lossless single-expert mirror fidelity is preferred over the default `Q4_0_32` host-RAM mirror (`mean_cos = 0.9891` vs `MIH1 kv=6`).

---

## Scope Boundaries

- **Custom runtime required:** `MIH1` packs run inside `Haro Engine` rather than stock `llama.cpp` GGUF loaders.
- **Date-flagged benchmarks:** `MATH-500` (2021) and `AIME 2024` carry contamination risk and are reported for comparability only.
- **Pending items:** Matching public quality evaluation on the `16 GB` Mac Mini M4 and expanded `LongBench v2` coverage remain queued.

---

## License & Acknowledgments

Released under the **Apache License 2.0** ([`LICENSE`](LICENSE)). Open credit to **`FITQ 2.0` (`Apache-2.0`, Morrowmake)** as the upstream quantization reference, **`DFlash2`** for speculative drafter weights, **`Haro Engine`** (`MuThetaLabs/haro`) for CUDA/Metal runtime and verification kernels, Dao AI Lab `SealKV` (`arXiv:2612.02036`), and `llama.cpp` / `ggml`.
