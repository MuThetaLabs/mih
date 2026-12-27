---
base_model: Qwen/Qwen4-35B-A3B
license: apache-2.0
tags:
  - quantization
  - moe
  - mih1
  - haro-engine
  - long-context
---

# Qwen4-35B-A3B-Mih42 Multi-Tier Model Card (v1.1.0 Draft)

Draft upgrade outside frozen `mih/` for [`MuThetaLabs/Qwen4-35B-A3B-Mih42`](https://huggingface.co/MuThetaLabs/Qwen4-35B-A3B-Mih42). Three of four tiers are open as Hugging Face PRs; `Ultra-24GB` is currently packing on Blackwell.

`MIH1` zero-LUT quantization packs for `Qwen4-35B-A3B` (`35B` total, `3B` active, native BF16 vision encoder and projector preserved), built to run with [`MuThetaLabs/haro`](https://github.com/MuThetaLabs/haro) (`v1.0.0`, Apache-2.0) and [`MuThetaLabs/mih`](https://github.com/MuThetaLabs/mih) (`v1.0.0`, Apache-2.0) with zero environment variables required (`--tier auto`).

## Tier release status

| Tier | Codec / recipe | Routed overlay size | Status | Verified quality / notes |
| :--- | :--- | ---: | :--- | :--- |
| **`Pro-24GB`** | `MIH1 kv=6`, Step 5 | `12,582,915,072 B` (`11.72 GiB`) | **OPEN [HF PR #1](https://huggingface.co/MuThetaLabs/Qwen4-35B-A3B-Mih42/discussions/1)** | `93.51%` QuantMark v1.0; `LiveCodeBench-v6` `119/175 (68.00%)` @ `250 W`; `GPQA Diamond` `84.85%` (`168/198`); `AIME-60` `54/60 (90.0%)` w/ `hybrid_fast` (`80 W`), `53/60 (88.3%)` (`250 W`) |
| **`Balanced-16GB`** | `MIH1 kv=5`, Damped-TAP | `10,569,649,152 B` (`9.84 GiB`) | **OPEN [HF PR #2](https://huggingface.co/MuThetaLabs/Qwen4-35B-A3B-Mih42/discussions/2)** | Offline `fast70` KL `0.13628612`, `87.2593%` fidelity; Stage-2 silicon & vision evals pending |
| **`Lite-8GB`** | `MIH1 kv=4`, Damped-TAP | `8,556,383,232 B` (`7.97 GiB`) | **OPEN [HF PR #3](https://huggingface.co/MuThetaLabs/Qwen4-35B-A3B-Mih42/discussions/3)** (`refs/pr/3` verified) | Offline `fast70` KL `0.22504654`, `79.8479%` fidelity (`0` nonfinite); Stage-2 silicon & vision evals pending |
| **`Ultra-24GB`** | `MIH1 kv=8`, plain Step 5 | `16,609,446,912 B` (`15.47 GiB`) | **Packing live on Blackwell** | `4`-layer probe: `0.022170` KL, `97.81%` 4L fid, `0` nonfinite; full 40L pack pending |
| **`Pro-24GB v1.1` candidate** | `MIH1 kv=6`, Damped-TAP | `12,582,915,072 B` (`11.72 GiB`, `+0 B`) | **NOT YET RELEASED (Stage-1/2 eval pending)** | Offline `fast70` KL `0.08355` vs Step 5 `0.08509` (`-1.82%`); Stage-2 public eval & vision pending |

No Stage-2 throughput or public benchmark scores are claimed for `Balanced-16GB`, `Lite-8GB`, or `Ultra-24GB` until matching silicon evaluations finish.

## Verified `Pro-24GB` (Step 5) benchmarks

All rows use greedy decoding, thinking off, `131,072`-token output cap, and enforced power limits (`0` request timeouts).

| Benchmark | Hardware | Result | Notes |
| :--- | :--- | :--- | :--- |
| **`QuantMark v1.0`** (`70/70`) | `250 W` RTX 3090 | **`93.51%`** (`KL 0.06715`) | vs `FITQ 2.0` `92.24%` (`13.34 GiB`) |
| **`LiveCodeBench-v6`** (`175/175`) | `250 W` RTX 3090 | **`119/175 (68.00%)`** | `362.75 tok/s`, Hard `41/80` (`+14`), 2-part merge disclosed; text-only (BF16 vision verified in Stage-1) |
| **`GPQA Diamond`** (`198`) | `250 W` RTX 3090 | **`168/198 (84.85%)`** | `330.1 tok/s` with `DFlash2` |
| **`AIME 2024+2025`** (`60`) | `16 GiB 80 W` Laptop 4090 / `250 W` RTX 3090 | **`54/60 (90.0%)`** (`hybrid_fast`) / **`53/60 (88.3%)`** | `154.99 tok/s` sust at `80 W`, `0` env vars, `0 B` leak; `AIME 2024` date-flagged for comparability only |
| **Native BF16 Vision** | `250 W` RTX 3090 | `MMMU` `70.2%` (`632/900`), `OCRBench v1` `872/1,000` | Vision encoder/projector kept in BF16 |
| **Apple M4 `16 GB` (`0`-swap)** | Stock M4 (`120 GB/s` UMA) | `K*=3`: `0K: 35.29`, `64K: 30.89`, `256K: 33.48` vs `26.92` AR (`+24.37%`) | `total_sw_d=0`, native `BF16` vision loaded; `AIME-60` `37/60` exact-int |

## Usage (`haro`, zero environment variables)

Auto-tier defaults (`--tier auto`) select the optimal KV, Split-MoE, and runtime profile directly from your chosen `.mih` tier and available VRAM.

```bash
haro-server \
  --model /path/to/qwen4_trunk.gguf \
  --mih /path/to/qwen4_mih1_tier.mih \
  --tier auto \
  --vision /path/to/mmproj-bf16.bin \
  --draft-vxdf /path/to/qwen4_dflash2_5l.vxdf \
  --ctx-size 1048576 \
  --yarn auto \
  --host 127.0.0.1 \
  --port 8080
```

## Formal Pre-Silicon Ledger (`146` Gates / `7,611` Theorems)

All design bounds and falsifications are published at [`lean.html`](https://muthetalabs.github.io/haro/lean.html): `146` standalone `Lean 4.36.0` gates, `7,611` proven theorems (`0` `sorry`, `0` custom axioms: `35` killed, `23` promoted, `88` conditional). Analytical bounds only (`silicon=NOT_RUN`).

## Credits

- **`DFlash2`:** speculative drafter weights.
- **`FITQ 2.0` (`Apache-2.0`, Morrowmake):** upstream quantization reference.
- **`Haro Engine`:** CUDA and Apple Metal runtime, Split-MoE offload, Splat-KV, and speculative-verification kernels.
- **`Mih`:** `MIH1` zero-LUT quantization toolchain.

## Limits and caveats

- **Custom runtime:** `MIH1` packs run on `Haro Engine` (`MuThetaLabs/haro`), not stock `llama.cpp`.
- **In-progress packs:** `Ultra-24GB` (`kv=8`) is packing on Blackwell and the `Pro-24GB v1.1` Damped-TAP candidate is pending Stage-1/2 evals.
- **Open PR Stage-2 status:** `Balanced-16GB` (PR #2) and `Lite-8GB` (PR #3) are open with offline `fast70` checks complete; Stage-2 silicon & vision evals are tracked next.
- **Vision preservation:** Native BF16 vision weights stay intact across every tier.
