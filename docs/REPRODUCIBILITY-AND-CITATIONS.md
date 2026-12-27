# Dec-26 arXiv, ICML 2027 & ICLR 2027 Reproducibility and Citation Bundle

Single copy-paste citation and reproducibility packet for `MuThetaLabs/haro`, `MuThetaLabs/mih`, our two ICML 2027 manuscript drafts (Papers 1 and 5), and our ICLR 2027 Workshop draft. Frozen `v1.0.0` release trees (`haro-oss-r1/` and `mih/`) remain untouched. All entries use verified values only (`0` placeholder claims; pre-silicon bounds remain labeled `silicon=NOT_RUN`).

---

## 1. Canonical BibTeX citation blocks

All four entries below are ready for arXiv / OpenReview / LaTeX `.bib` files. Replace placeholder `eprint` / `url` fields only after Marco publishes the corresponding arXiv IDs.

```bibtex
@software{mutheta2026haromih,
  title   = {Haro Engine and Mih Codec (v1.1.0): Consumer-GPU Inference for Sparse MoE Models at 64K--4M Context},
  author  = {{MuTheta Lab}},
  year    = {2026},
  version = {1.1.0},
  license = {Apache-2.0},
  url     = {https://github.com/MuThetaLabs/haro},
  note    = {Companion codec repository: https://github.com/MuThetaLabs/mih. Credits FITQ 2.0 (Apache-2.0, Morrowmake) and DFlash2 speculative drafter weights.}
}

@inproceedings{mutheta2027mih1,
  title     = {MIH1 and TQT: Zero-LUT Four-Tier Quantization for 35B Sparse MoE Inference on 8--24 GiB Consumer GPUs},
  author    = {{MuTheta Lab}},
  booktitle = {International Conference on Machine Learning (ICML) Draft},
  year      = {2027},
  note      = {Source: paper1\_mih1\_tqt.tex. Openly credits FITQ 2.0 (Apache-2.0, Morrowmake) as upstream quantization reference and DFlash2 for speculative drafter weights. Evaluates Pro-24GB (kv=6), Balanced-16GB (kv=5), Lite-8GB (kv=4), and Ultra-24GB (kv=8).}
}

@inproceedings{mutheta2027splatkv,
  title     = {Splat-KV: Sub-Byte Paged Sparse KV Caching for 64K--4M Context Serving on Single Consumer Accelerators},
  author    = {{MuTheta Lab}},
  booktitle = {International Conference on Machine Learning (ICML) Draft},
  year      = {2027},
  note      = {Source: paper5\_splat\_kv.tex. Covers 250.00 W RTX 3090 (64K--4M flat at 20.13 GiB), 80.000 W RTX 4090 Laptop (64K--1M), 16 GB Mac Mini M4 (0 swap-outs through 945K), and 96 GB RTX PRO 6000 Blackwell 64K RULER-13 (Qwen3-8B scope disclosed).}
}

@inproceedings{mutheta2027leangates,
  title     = {Pre-Silicon Falsification of Consumer-GPU MoE Inference Designs Using Standalone Lean 4.36.0 Gates},
  author    = {{MuTheta Lab}},
  booktitle = {ICLR Workshop Draft},
  year      = {2027},
  note      = {Source: iclr2027\_workshop\_lean\_gates.tex. 146 public Lean 4.36.0 gates totaling 7,611 proven theorems (0 sorry, 0 custom axioms: 35 killed, 23 promoted, 88 conditional). Standard axioms only: propext, Classical.choice, Quot.sound. Analytical bounds only (silicon=NOT\_RUN).}
}
```

### Mandatory upstream & peer credits (`Apache-2.0`)

- **`FITQ 2.0` (`Apache-2.0`, Morrowmake):** Upstream quantization reference (`92.24%` fidelity at `13.34 GiB` vs `MIH1` Step 5 `93.51%` at `11.72 GiB` on `QuantMark v1.0`).
- **`DFlash2`:** Openly credited for speculative drafter weights; `Haro Engine` contributes the runtime and speculative verification kernels.
- **`Lean 4.36.0` (de Moura and Ullrich):** Standalone kernel verification for all `146` public pre-silicon gates (`7,611` proven theorems, `0` `sorry`, `0` custom axioms).

---

## 2. ICML / ICLR Reproducibility Checklist

### Verified hardware tiers & enforced power caps

| Tier | Hardware | Power / Memory Envelope | Verified Reference Scope |
| :--- | :--- | :--- | :--- |
| **Desktop `24 GiB`** | Home VM RTX 3090 (`sm_86`) | **`250.00 W`** enforced (`1 Hz` NVML) | `64K..4M` (`20.13 GiB` flat), `LCB-v6` `119/175`, `GPQA` `168/198`, `AIME-60` `53/60`, `MMMU` `70.2%`, `OCRBench v1` `872/1,000` |
| **Laptop `16 GiB`** | RTX 4090 Laptop (`sm_89`) | **`80.000 W`** enforced (`1 Hz` NVML) | `8/12/16 GiB` tiers, `64K..1M` (`960K`), `MATH-500` `489/500`, `AIME-60` `54/60 (90.0%)` |
| **Unified `16 GB`** | Stock `16 GB` Mac Mini M4 (`120 GB/s` UMA) | Pure Metal, **`0` OS swap-outs** (`sw_d=0`) | `0K: 35.29`, `64K: 30.89`, `256K: 33.48` (`+24.37%` vs AR `26.92`), `512K: 31.1`, `945K: 30.0 tok/s`, `AIME-60` `37/60` (`0` swap) |
| **Workstation `96 GB`** | RTX PRO 6000 Blackwell (`sm_120`) | `96 GB` VRAM | `64K` 13-task `RULER` `96.15%` (`500.8 MiB` GPU KV, `Qwen3-8B` scope disclosed) |

### Protocol & serving hygiene (every reported run)

- **Determinism & sampling:** `seed=0`, `repeat=1` (strictly disjoint first-exposure prompt; no cross-repeat averaging on stateful servers or drafters).
- **Output token cap:** `max_tokens=131,072` (`128K`) on all `>=256K` models (preventing `stop_reason: length` truncation on coding/math agents).
- **Zero hidden env-var soup:** `zero_haro_env_vars=True` auto-per-tier defaults verified for release recipes; opt-in flags explicitly disclosed wherever used (e.g., `1M` laptop `topk=16 + quad`).
- **Decode & latency reporting:** Always pair repeat-1 `tok/s`, full-window and `>=15 s` loop-free decode `tok/s`, cold TTFT (including cooldowns), warm turn-2 TTFT, and vision/parity status (`PASS`/`NOT_RUN`).
- **Memory & thermal safety:** Enforce `0 B` VRAM leak, `0` power-cap breaches (`<79.995 W` EC thermal-latch kill guard on laptop `4090`), and `0` OS swap-outs on Mac Mini M4 (`vm_stat` `sw_d=0`).

### Automated forensic & consistency gates

1. **Raw-JSON forensic gate:** `python audit_run_receipt.py --dir <run_dir>` checks repeat-1/repeat-2 replay ratios (`rep_1 / rep_0 > 1.05` rejected), EOS completion rates (`>=80%`), compressibility, and raw output tails before any result enters public tables.
2. **LaTeX bundle gate:** `python -X utf8 verify_latex_bundle_ready.py` enforces pure LF (`CR=0`), balanced braces/environments, zero missing BibTeX keys (`37` verified entries), `brand_lint.py` `0` errors, and matching category sums across all `3` `.tex` files (`146` gates / `7,611` theorems = `35 + 23 + 88`).
3. **Staging consistency gate:** `python -X utf8 audit_staging_consistency.py --report-only` checks canonical counts, stale PR #3 strings, card alignment, and active internal IDs (`0` errors).
4. **Ship manifest gate:** `python -X utf8 build_v110_final_ship_manifest.py` verifies readiness, Stage-2 receipts, LaTeX, Lean `0` sorry / `0` custom axioms, frozen `v1.0.0` tree mtimes, and zero denylist/held-local leaks.
5. **Pre-silicon Lean audit:** Run `lean.exe -j1 -M1536 <Gate>.lean` with `CUDA_VISIBLE_DEVICES=-1` and `OMP_NUM_THREADS=1`; confirm `0` warnings, `0` `sorry`, and `#print axioms` restricted to `propext`, `Classical.choice`, and `Quot.sound`.

### Open HuggingFace checkpoint PRs (`MuThetaLabs/Qwen4-35B-A3B-Mih42`)

| Tier | Quant / Stride | Exact Size | PR Link & Status |
| :--- | :--- | ---: | :--- |
| **`Pro-24GB`** | `MIH1 kv=6` (Step 5) | `12,582,915,072 B` (`11.72 GiB`) | [HF PR #1](https://huggingface.co/MuThetaLabs/Qwen4-35B-A3B-Mih42/discussions/1) (Open; Stage-2 `AIME-60` `54/60` & `LCB-v6` `119/175` verified) |
| **`Balanced-16GB`** | `MIH1 kv=5` (Damped-TAP) | `10,569,649,152 B` (`9.84 GiB`) | [HF PR #2](https://huggingface.co/MuThetaLabs/Qwen4-35B-A3B-Mih42/discussions/2) (Open; byte-verified; Stage-2 evals open) |
| **`Lite-8GB`** | `MIH1 kv=4` (Damped-TAP) | `8,556,383,232 B` (`7.97 GiB`) | [HF PR #3](https://huggingface.co/MuThetaLabs/Qwen4-35B-A3B-Mih42/discussions/3) (Open, `refs/pr/3` verified; Stage-2 evals open) |
| **`Ultra-24GB`** | `MIH1 kv=8` (plain Step 5) | `16,609,446,912 B` (`15.47 GiB`) | Full `40`-layer packing running on Blackwell (`4`-layer probe passed cleanly) |

### Scope & contamination disclosures

- `MATH-500` (2021) and `AIME 2024` carry contamination risk and are included for comparability only.
- The `64K` 13-task `RULER` sweep (`96.15%` at `500.8 MiB`) ran on `Qwen3-8B` (RTX PRO 6000 `96 GB`), not `Qwen4-35B-A3B`.
- `LiveCodeBench-v6` (`119/175`) combines original rows `0..111` with re-graded rows `112..174` after a grader fix (text-only; `BF16` vision verified in Stage-1).
- All `146` `Lean 4.36.0` gates establish analytical model bounds (`silicon=NOT_RUN`); live hardware claims require signed `results.json` / `SUMMARY.json` receipts.
