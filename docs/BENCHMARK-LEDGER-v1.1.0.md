# Dec-26 Public Benchmark Ledger (Quick Reference)

Single scannable sheet for Marco's replies and `v1.1.0` launch drafting. Every number below comes from verified disk receipts (enforced power caps, `131,072` max output tokens, `0` hidden env vars unless labeled opt-in). Both `v1.0.0` push trees (`MuThetaLabs/haro` `acf6ece` and `MuThetaLabs/mih` `44f3301`) remain byte-frozen.

## Verified Hardware & Quality Matrix

| Tier / Stack | Context / Eval | Verified Result | Memory / Notes |
| :--- | :--- | :--- | :--- |
| **`8 GiB` `80 W` Laptop RTX 4090** | `64K` (`Q8_0` / `hybrid_fast`) | `56.43 -> 69.96 tok/s` (`+24.0%`) | `2,220` resident (`+561`), `0` breaches, `0` leak |
| **`8 GiB` `80 W` Laptop RTX 4090** | `128K` (`Q8_0` / `hybrid_fast`) | `41.66 -> 48.61 tok/s` (`+16.7%`) | `1,554` resident, long-range recall intact |
| **`8 GiB` `80 W` Laptop RTX 4090** | Coding / agent / math quality gate | Parity tie vs `Q8_0` ref (`+20.7%` agent `tok/s`) | `50.28 -> 60.67` overall, `59.73 -> 67.50` server, `0` timeouts, BF16 vision intact (paired speed run) |
| **`12 GiB` `80 W` Laptop RTX 4090** | `64K` (`Q8_0` / `hybrid_fast`) | `93.68 -> 109.00 tok/s` (`+16.4%`) | `5,108` resident, `0` breaches, `0` leak |
| **`12 GiB` `80 W` Laptop RTX 4090** | `512K` (`Q8_0` / `hybrid_fast`) | `73.21 -> 76.24 tok/s` (`+4.1%`) | `5,047` resident, long-range recall intact |
| **`16 GiB` `80 W` Laptop RTX 4090** | `64K` (`Q8_0` / `hybrid_fast`) | `129.50 -> 136.04 tok/s` (`+5.1%`) | `8,433` resident, BF16 vision intact |
| **`16 GiB` `80 W` Laptop RTX 4090** | `256K` (`topk=16`, stacked) | `130.15` (`Q8_0`) / **`136.37 tok/s`** (stacked) | `1,964.8` prefill, BF16 vision passed (`f16_downconv=0`), `0` breaches, `0` leak |
| **`16 GiB` `80 W` Laptop RTX 4090** | `1M` (`960K`, opt-in `topk=16 + quad`) | **`105.16 tok/s`** (`Q8_0` high) / `95.10` (`hybrid_fast` retry) | `15.51 GiB` peak; retry improved step (`24.59 -> 22.68 ms`), prefill (`1,621.7`), hits (`98.94%`) |
| **`16 GiB` `80 W` Laptop RTX 4090** | `MATH-500` / `AIME 2024+2025` (`hybrid_fast` + Step 5 ATH) | `489/500 (97.80%)` / **`54/60 (90.0%)`** (`A24=27/30`, `A25=27/30`) | `+2` vs `Q8_0` `52/60`; `154.99` sust / `177.76` mean `tok/s`, `82.2%` res., `0` env vars, `0` breaches, `0` leak; text-only pass (`vision=NOT_RUN`) |
| **`24 GiB` `250 W` Home VM RTX 3090** | `64K` / `256K` / `1M` / `4M` | `339.6` / `261.5` / `202.3` / `174.8 tok/s` | `20.13 GiB` VRAM flat @ `4M`, `0` env vars |
| **`24 GiB` `250 W` Home VM RTX 3090** | `QuantMark v1.0` (`70/70`) | **`93.51%`** (`KL 0.06715`, `11.72 GiB`) | `MIH1` Step 5 vs `FITQ 2.0` `92.24%` (`13.34 GiB`) |
| **`24 GiB` `250 W` Home VM RTX 3090** | `GPQA Diamond` / `AIME 2024+2025` | **`168/198 (84.85%)`** / **`53/60 (88.3%)`** | `330.1` / `352.0 tok/s` with `DFlash2` |
| **`24 GiB` `250 W` Home VM RTX 3090** | `LiveCodeBench-v6` (`175`, Step 5) | **`119/175 (68.00%)`** (`+9` vs `110/175`) | AtCoder `66/112`, LeetCode `53/63`, Hard `41/80` (`+14`), `362.75 tok/s`, `98.29%` EOS, `0 B` leak; 2-part merge post grader fix; text-only (BF16 vision verified in Stage-1) |
| **`24 GiB` `250 W` Home VM RTX 3090** | Native BF16 Vision (`MMMU` / `OCRBench v1`) | `70.2%` (`632/900`) / `872/1,000` | `0` recaptures; BF16 encoder/projector |
| **Stock `16 GB` Mac Mini M4** | `0K` / `64K` / `256K` / `512K` / `945K` | `34.4` / `30.3` / `29.4` / `31.1` / `30.0 tok/s` | `~3.2-3.5 GiB` RSS, `0` OS swap-outs, Metal auto-tier |
| **`96 GB` RTX PRO 6000 Blackwell** | `64K` 13-task `RULER` (`Qwen3-8B`) | **`96.15%`** (`500.8 MiB` GPU KV) | `18.40x` smaller vs BF16 `93.85%` (`9,216 MiB`) |
| **Damped-TAP (`full40`, `MIH1 kv=6`)** | `QuantMark fast70` (`72,743` tok) | `KL 0.08355` vs Step 5 `0.08509` (`-1.82%`) | `12,582,915,072 B` (`+0 B`), `91.985%` fid, `2,135,334` TAP wins |
| **`Lite-8GB` (`MIH1 kv=4`, Damped-TAP)** | Open [HF PR #3](https://huggingface.co/MuThetaLabs/Qwen4-35B-A3B-Mih42/discussions/3) (`refs/pr/3` verified, `fast70`, `72,743` tok) | `KL 0.22504654` (`79.8479%` fid) | `8,556,383,232 B` (`7.97 GiB`), `scales_checked=251,658,240`, `nonfinite=0`, `slot0_err=0.0`, `vram_leak=0`; Stage-2 pending |
| **`Balanced-16GB` (`MIH1 kv=5`, Damped-TAP)** | Open HF PR #2 (`fast70`, `72,743` tok) | `KL 0.13628612` (`87.2593%` fid) | `10,569,649,152 B` (`9.84 GiB`), `nonfinite=0`, `slot0_err=0.0`, `vram_leak=0`; Stage-2 pending |
| **`9B -> 4B` `BF16` LoRA (Colab L4)** | Stage-1 `64`-item math/coding screen | **`40/64 (62.50%, +4/-0)`** (`KL -10.7%`) | `85.0 MB`, `r=32`, vs `36/64` stock `4B`, `37/64` shuffled control |

## Mac Mini M4 `16 GB` Metal `AIME-60` (Verified Receipt)

Verified receipt from `haro-metal-r45c-aime60-m4` (`results.json`, pure Metal auto-tier, `zero_haro_env_vars=true`, `0` OS swap-outs across `9.94 h` / `35,777.64 s`).

| Field | Value |
| :--- | :--- |
| **Hardware / Runtime** | Stock `16 GB` Mac Mini M4 (`120 GB/s` UMA), pure Metal auto-tier (`0` hidden env vars) |
| **OS Swap-Outs** | **`0`** (`sw_d=0` across `9.94 h` wall time) |
| **`AIME 2024` (`30` problems)** | Official-int **`20/30`** (raw string match `17/30`, `+3` leading-zero flips: `025`, `055`, `045`) |
| **`AIME 2025` (`30` problems)** | Official-int **`17/30`** (raw string match `15/30`, `+2` leading-zero flips: `070`, `082`) |
| **`AIME-60` Combined (`60` problems)** | Official-int **`37/60 (61.67%)`** (`+5` vs raw string match `32/60`, `53.33%`) |
| **Completed Problems (`45/60`)** | **`37/45 (82.22%)`** official-int (`15` problems hit `1,800 s` timeout) |
| **Decode Speed / Tokens** | **`43.62 tok/s`** mean (`40.60 tok/s` sustained on completed; `355,775` tokens; `9.95 agg tok/s` incl. timeouts) |
| **Vision / Disclosures** | Text-only pass (`vision=NOT_RUN`); `AIME 2024` flagged for contamination comparability only |

## Active `[PENDING]` Items (Do Not Claim Yet)

- **`[PENDING]`** `8 GiB` async DMA staging determinism audit (`Mode A`); Stage-2 silicon and vision evals for `Balanced-16GB` (`kv=5`, open HF PR #2) and `Lite-8GB` (`kv=4`, open HF PR #3, `refs/pr/3` verified).
- **`[PENDING]`** `Ultra-24GB` (`kv=8`, `15.47 GiB`, plain Step 5) full `40`-layer pack running on Blackwell (`4`-layer probe passed cleanly: `nonfinite=0`, `4m 19s/layer`; plain Step 5 beat Damped-TAP at `kv=8` at `0.022170` KL / `97.81%` `4`-layer fidelity vs `0.022261`).
- **`[PENDING]`** Damped-TAP (`full40`) Stage-2 public eval and vision check; Mac Mini M4 other public quality evals and `256K..1M` `K*=3` sweep (`AIME-60` completed at `37/60`, `0` swap-outs).
- **Mac Mini M4 `0K`/`64K` Metal `K`-sweep (`haro-m4-spec-k-sweep-0swap-r2`, `total_sw_d=0`, native `BF16` vision loaded):** **`K*=3` grouped Metal** wins `0K` at **`35.29 tok/s`** (`+22.45%` vs `K=0` AR `28.82`, `+5.94%` vs `K=8` default `33.31`) and `64K` at **`30.89 tok/s`** (`+11.36%` vs `K=0` AR `27.74`, `+3.14%` vs `K=8` default `29.95`); `256K..1M` arms pending (`r2` `1M` arm aborted).
- **NEW live `16 GB` Mac Mini M4 Metal `0`-swap `256K` ATH:** **`K*=3` grouped Metal** hit **`33.48 tok/s`** at `256K` (`236K` filled, **`+24.37%` vs `K=0` AR `26.92 tok/s`** and `+13.9%` vs prior `29.40 tok/s`, `3/3` needles, `pf=235.59 tok/s`, `sw_d=0`, native `BF16` vision loaded; `512K` / `1M` arms continuing live).

## Laptop `80.000 W` 16-Arm Silicon A/B (`p2q-v3`, Verified)

Receipt: `haro-laptop-p2qv3-4feature-ab-80w` (`SUMMARY.json`, `RESULT.md`, `all_ok=True`, `verdict=FIX`, `zero_haro_env_vars=True`, `overrides=0`, `15.49 / 15.9 GiB` peak VRAM, `0 B` leak, `0` power breaches, `max_tokens=131,072`, `repeat=1`, `seed=0`, `vision=NOT_RUN`).

| Experiment / Feature | Silicon Result (`80.000 W` Laptop RTX 4090) | Key Counters / Disposition |
| :--- | :--- | :--- |
| **Dynamic Heat-LRU vs static freeze** | **`8 GiB`: `54.41` vs `38.47 tok/s` (`+41.4%`)**; **`12 GiB`: `94.15` vs `52.64 tok/s` (`+78.9%`)** | Hit rates: `65.8%` vs `15.0%` (`8 GiB`), `95.4%` vs `51.1%` (`12 GiB`); static freeze dropped |
| **Prefill phase profiler** | **`64K`: `2,218.6 tok/s`** (`47,998` tok / `21.63 s`); **`256K`: `2,095.2 tok/s`** (`195,994` tok / `93.54 s`) | **`81.43%` / `81.44%`** fusion-eligible coverage (MoE `50.1-51.4%`, GDN `17.3-17.5%`, dense `14.4-14.6%`, Splat `15.6-16.7%`) > `71.49%` `2x` target |
| **`8 GiB` async DMA staging (Mode A)** | **`64K`: `53.88 -> 57.55 tok/s` (`+6.81%`)**; **`128K`: `52.18 -> 59.72 tok/s` (`+14.45%`)** | Held for determinism audit before default promotion |
| **Zero-trigger experimental probes** | Shadow router probe (`135.49 / 102.59 tok/s`, null telemetry); copy-draft (`145.23 -> 135.28 tok/s` @ `1M`, `-6.85%`, `0` attempts / `0` hits; math `233.0 -> 233.83`) | Caught pre-release and flagged `FIX` (not shipped as default) |

- **Formal Pre-Silicon Suite (`Lean 4.36.0`, `silicon=NOT_RUN`):** **`146` public gates / `7,611` proven theorems** (`0` `sorry`, `0` custom axioms: `35` killed, `23` promoted, `88` conditional; historic `3,000+` theorem milestone crossed).

## Scope & Credits

- `MATH-500` (2021) and `AIME 2024` carry contamination risk and are listed for comparability only. The `64K` 13-task `RULER` sweep was measured on `Qwen3-8B`, not `Qwen4-35B-A3B`.
- `1M` retry gap (`95.10` vs `105.16 tok/s`) came from `DFlash2` draft acceptance variance (`43.96%` vs `53.88%` across different passkey strings), not paging.
- Credits: **`DFlash2`** (drafter weights), **`FITQ 2.0` (`Apache-2.0`, Morrowmake)** (upstream quant reference), **`Haro Engine`** (runtime/kernels), **`Mih`** (`MIH1` zero-LUT codec).
