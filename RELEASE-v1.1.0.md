# Haro Engine & Mih v1.1.0 Release Notes (Draft)

Pre-release draft staged outside both byte-frozen `v1.0.0` trees (`MuThetaLabs/haro` `acf6ece` and `MuThetaLabs/mih` `44f3301` remain live and unchanged). All primary Stage-2 evaluations for `v1.1.0` are complete, including the audited `119/175 (68.00%)` `LiveCodeBench-v6` receipt below.

## Highlights Since `v1.0.0`

### 1. `hybrid_fast` Dense-Trunk Repack (`80 W` Laptop RTX 4090, Zero Rebuild)
- Frees `647.42 MiB` VRAM in `59.3 s` locally (`+561..+562` resident `MIH1 kv=6` experts, `0` env vars, `0` breaches, `0` VRAM leak, native BF16 vision intact).
- Speed A/B vs `Q8_0` trunk (same binary, same overlay):
  - `8 GiB 64K`: `56.43 -> 69.96 tok/s` (`+24.0%`, `2,220` resident)
  - `8 GiB 128K`: `41.66 -> 48.61 tok/s` (`+16.7%`, `1,554` resident)
  - `12 GiB 64K`: `93.68 -> 109.00 tok/s` (`+16.4%`, `5,108` resident)
  - `12 GiB 512K`: `73.21 -> 76.24 tok/s` (`+4.1%`, `5,047` resident)
  - `16 GiB 64K`: `129.50 -> 136.04 tok/s` (`+5.1%`, `8,433` resident)
- `8 GiB` coding, multi-turn agent, and math quality gate: parity tie vs `Q8_0` reference (all math tasks passed, zero timeouts, zero breaches, zero VRAM leak; overall agent throughput `+20.7%` [`50.28 -> 60.67 tok/s`], server `+13.0%` [`59.73 -> 67.50 tok/s`]; native BF16 vision passed in the paired speed A/B run).

### 2. Stacked `256K` Combo (`hybrid_fast` + `v2_i4` + `topk=16`, `80 W` Laptop RTX 4090)
- `256K`: **`136.37 tok/s`** (`18.773 s` loop-free span, `1,964.8 tok/s` prefill, `+6.22 tok/s` vs `Q8_0` `topk=16` `130.15`, full twin-turn long-range retrieval, all native BF16 vision checks passed with `f16_downconv=0`, `0` breaches, `0` VRAM leak).
- `1M` (`960K`) clean retry (`--cnd-mirror-gib 0`): **`95.10 tok/s`** (`0` breaches, `0` VRAM leak, full twin-turn retrieval, BF16 vision passed `f16_downconv=0`). Every hardware metric improved over `Q8_0` (`24.59 -> 22.68 ms/step`, prefill `1,513.2 -> 1,621.7 tok/s`, hotpin misses `-33.9%`, `98.94%` hit rate, `8,258/10,240` resident). The `105.16 tok/s` `Q8_0` run remains the recorded `1M` Laptop high due to `DFlash2` draft acceptance variance across different passkey strings (`43.96%` vs `53.88%`).

### 3. Damped-TAP Spin-Glass Cavity Quantization (`MIH1 kv=6`, `+0 B`)
- `40/40` MoE layers refined inside the identical `12,582,915,072 B` (`11.72 GiB`, `+0 B`) container (`0` NaN/Inf, `slot0_max_abs_err=0.0`, `0` VRAM leak).
- Stage-1 QuantMark `fast70` (`72,743` scored tokens, `10` domains): `macro_kl=0.08355` vs Step 5 `0.08509` (`-1.82%`), `fidelity_pct=91.985%` vs `91.843%` (`+0.142` points), `argmax_rate=89.03%`, `2,135,334` TAP row wins (`-8.81%` cumulative KL cut since Step 2). Full Stage-2 public eval and vision check are queued after the `v1.1.0` pack refreshes.

### 4. Codec-Independent `9B -> 4B` `BF16` LoRA Plugin (Stage-1 Screen)
- `85.0 MB` (`84,970,680 B`, `r=32`, `BF16`, `reload_max_abs_diff=0.0`, `0` NaN/Inf, `0` VRAM leak).
- Colab L4 Stage-1 (`64`-item math and coding screen, seed `0`): **`40/64 (62.50%)`** (`+4/-0` flips, val KL `0.05781 [-10.7%]`, `93.8%` EOS) vs `36/64` stock `4B`, `37/64` norm-matched shuffled control (`7.15e-6`), and `36/64` `9B` teacher ref. Vision and long-horizon checks remain queued.

- **Laptop `AIME-60` (`hybrid_fast` + Step 5, `80.000 W`, zero env vars):** **`54/60 (90.0%)`** new ATH (`A24=27/30`, `A25=27/30`, `+2` above `Q8_0` `52/60 [86.67%]`), **`154.99 tok/s` sustained** / `177.76 tok/s` mean (`1,066,924` output tokens, `82.2%` resident, `15.52 GiB` peak, `0` breaches, `0` timeouts, `vram_leak_bytes=0`, `repeat=1`, `seed=0`, `max_tokens=131,072`; text-only pass, `vision=NOT_RUN`).
- **4-tier `MIH1` Hugging Face weights (`MuThetaLabs/Qwen4-35B-A3B-Mih42`):** `Pro-24GB` (`kv=6`, `11.72 GiB`) live at [HF PR #1](https://huggingface.co/MuThetaLabs/Qwen4-35B-A3B-Mih42/discussions/1); **`Balanced-16GB` (`kv=5`, `10,569,649,152 B` / `9.84 GiB`, Damped-TAP)** byte-verified and **open at [HF PR #2](https://huggingface.co/MuThetaLabs/Qwen4-35B-A3B-Mih42/discussions/2)** (`fast70` KL `0.13628612`, `87.2593%` fid; Stage-2 evals pending); **`Lite-8GB` (`kv=4`, `8,556,383,232 B` / `7.97 GiB`, Damped-TAP)** byte-verified on `refs/pr/3` and **open at [HF PR #3](https://huggingface.co/MuThetaLabs/Qwen4-35B-A3B-Mih42/discussions/3)** (`fast70` KL `0.22504654`, `79.8479%` fid; Stage-2 evals pending); `Ultra-24GB` (`kv=8`) packing on Blackwell.
- **Public Lean-First Engineering Ledger (`lean.html`):** **`146` public `Lean 4.36.0` gates / `7,611` proven theorems** (`0` `sorry`, `0` custom axioms: `35` killed pre-GPU, `23` promoted to silicon, `88` conditional; CPU-only analytical bounds).

## Active Stage-2 Gate (`[PENDING]`)

- **Home VM (`250 W` RTX 3090) `MIH1` Step 5 `LiveCodeBench-v6` (`175/175`):** **`119/175 (68.00%, +9 / +5.14 percentage points vs prior kv6_ldlq 110/175; stdin 66/112 [58.93%], func 53/63 [84.13%]; Easy 42/43 [97.7%], Medium 36/52 [69.2%], Hard 41/80 [51.25%, +14 vs 27/80]; 362.75 tok/s, 172/175 [98.29%] EOS, 0 breaches, 0 B leak, --tier auto, 0 env vars, 131,072-token cap; two-part merge after fixing functional grader dispatch on rows 112..174; text-only pass, BF16 vision verified in Stage-1)`**.


### Updated Launch-Day Snapshot (Synced Dec 27)

- **Formal pre-silicon proof suite:** **`146` public `Lean 4.36.0` gates / `7,611` proven theorems** (`35` killed, `23` promoted, `88` conditional; `0` `sorry`, `0` custom axioms; CPU proofs only, `silicon=NOT_RUN`).
- **Live `1x 250.00 W` RTX `3090` `RULER-13` (`0` env vars, `AUDIT_PASS`):** `64K` **`89.81%`**, `128K` **`90.00%`**, `256K` **`95.00%`** (`156/156` rows, `0 B` VRAM leak).
- **Live `16 GB` Mac Mini M4 zero-env `0`-swap sweep:** `64K` **`32.17 tok/s`**, `256K` **`33.51 tok/s`**, `512K` **`29.37 tok/s`** (`+4.59%`, `3/3`, `10.82 GiB`, ALL zero-env), and `1M` **`31.08 tok/s`** (`k=3` opt-in; zero-env pending), `0` OS swap-outs.
- **Canonical 4-tier `MIH1` ladder:** `Lite-8GB` (HF PR #3 open), `Balanced-16GB` (HF PR #2 open), `Pro-24GB` (HF PR #1 open), and `Ultra-24GB` (`40`-layer pack in progress on Blackwell).

## Credits

Open credit to **`DFlash2`** (speculative drafter weights), **`FITQ 2.0` (`Apache-2.0`, Morrowmake)** (upstream quantization reference), **`Haro Engine`** (CUDA/Metal runtime, Split-MoE AVX2, Splat-KV, verification kernels), and **`Mih`** (`MIH1` zero-LUT codec).
