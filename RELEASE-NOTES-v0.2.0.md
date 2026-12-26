# GitHub Release Notes - `MuThetaLabs/mih` (`v0.2.0`)

### Release Title
`Mih v0.2.0: 214 Lean 4.36.0 Proofs, 748B DeepSeek 40/40 Dual-Codec Pack, 4-Vendor LOP3.LUT SDK, and Zero-Spill L4 Codec Kernels`

### Release Body
```markdown
**Mih v0.2.0** updates the open-source Apache-2.0 zero-LUT trellis codec and formal verification repository with `190` new Lean `4.36.0` `LOP3.LUT` silicon theorems, the completed `40/40`-layer `DeepSeek-V4.1-Flash (748B)` dual-codec pack, a four-vendor proof-carrying `LOP3.LUT` compiler SDK, and audited standalone NVIDIA L4 codec and multi-tenant kernels.

## Highlights

### Mechanized Lean `4.36.0` formal verification (`214` theorems across Papers 1 & 9, `0 sorry`)
- **Core `MIH1` / `TQT` codec proofs (`Paper 1 v2`):** `24` stated theorems (`65` lemmas, `0 sorry`, standard axioms only) covering zero-LUT register decode, finite floating-point scale clamping, and fused-GEMV duality.
- **Proof-carrying `LOP3.LUT` silicon circuits (`Paper 9`, `11` pp, arXiv-ready):** `190` formal theorems (`112` positive proofs and `78` inversion-rejected counterexamples, `0 sorry`, `100%` `leanchecker` replayed, standard axioms only) proving an exhaustive `256/256` truth-table bijection across four hardware targets, zero-false-negative hierarchical pruning, cross-tenant non-interference, and a fail-closed `32 KiB` L1 instruction-cache budget.

### Full `DeepSeek-V4.1-Flash (748B)` `40/40` dual-codec pack
- All `40/40` MoE layers (`15,360` routed experts, `0` non-finite scales, exact byte conservation) packed on a rented RTX A5000 for roughly `$1.27` total compute:
  - `MIH1` zero-LUT 2-bit base container: `166.11 GiB` (`13.104 dB` mean SQNR)
  - `Q4_128` 4-bit companion tier: `268.95 GiB` (`18.319 dB` mean SQNR)
  - `DSpark` multi-token draft-head weights (`VXDF`): `7.39 GiB`
  - Total packed size: `442.45 GiB`

### Four-vendor proof-carrying `LOP3.LUT` compiler SDK
- Compiles the exact same Lean-verified Boolean specifications to four targets with `12/12` CPU tests passing:
  - **NVIDIA CUDA PTX (`lop3.b32`):** `19` `LOP3.LUT` SASS instructions, `0` spills across `sm_75`/`sm_80`/`sm_86`/`sm_89`.
  - **Apple Metal MSL (`.metal`):** exact `metal::bitselect` bitwise lowerings.
  - **ARM64 NEON (`.hpp`):** exact `vbslq_u32` vector intrinsics across all `9` canonical opcodes.
  - **FPGA Verilog (`.v`):** synthesizable `LUT3` and `8x`-tiled `LUT6` structural RTL (`256/256` exact).

### Standalone NVIDIA L4 (`sm_89`) codec and multi-tenant kernels (`0` spills in SASS, `Vision: NOT_RUN`)
These measurements come from isolated CUDA kernel benchmarks (`0` `LDL`/`STL` spills, `0` swap, `Vision: NOT_RUN`; full vision inference is validated on live Haro serving builds):
- **Fused `K5/V3` + folded WHT:** `+6.09 dB` live SQNR lift, `0/256` round-trip diffs, `2.274x` vs FP16 and `2.485x` vs `K8/V4` at `4M`.
- **`DEFECT KV` pre-RoPE pair codec:** `3.98 bpw`, `7.814x` MSE reduction vs uniform quantization, `206.2 GB/s` effective HBM bandwidth.
- **Zero-LUT signed-scale trellis floor:** `99.49%` negative-dot MSE reduction, `0 B` lookup table, `0` violations.
- **`64 KiB` Virtual `PTE-Tuning`:** `32` tenants, `1,000` switches, `48.713 us` average switch+dispatch, `0-ULP` identity exact, `0` cross-tenant bleed, `0` base weight mutation, `360,448x` clone savings (`16,384` blocks), `12.27%` GEMV indirection overhead (`14.37` vs `12.80 us`).

## Hardware Envelope & Known Limits
- **Standing caps:** Home VM RTX 3090 `250.00 W`, Laptop RTX 4090 `80.000 W`, Edge 12 GB RTX 2060 `125.0 W` (`<= 150.0 W`), Apple Mac Mini M4 `0` OS swap-outs, and default output limit of `131,072` tokens (`128K`). Currently `3/4` demo machines are formally audited `12/12` pass (Apple M4 final `1M` verification pending).
- **Known limits:** Live end-to-end serving of the `748B` DeepSeek pack has not yet run; physical FPGA place-and-route `F_max`/power remains future work; compiled `LOP3.LUT` circuits fail closed past `2,048` gates (`32 KiB`); and full-dataset matched-BF16 public quality evaluation across all codec tiers remains ongoing.
```
