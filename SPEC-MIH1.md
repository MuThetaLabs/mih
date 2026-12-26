# MIH1 v1 Binary Container and Zero-LUT Bitplane Specification

This document specifies the **`MIH1` v1** binary container format emitted by `mih/mih1_writer.py` and decoded by the `cuda/mih7_tqt_encode.cu` and `Haro Engine` zero-LUT `TQT-c2` kernels.

## 1. File Layout

All multi-byte integers are little-endian. All section and role offsets are aligned to `64` bytes.

| Offset | Size | Content |
| :--- | :--- | :--- |
| `0` | `512 B` | `MIH1` v1 header (`magic = "MIH1"`, version, flags, layer/expert/hidden/FFN dims, `kv`, source tag) |
| `512` | `n_layers * 64 B` | Layer directory (`base_off`, `base_bytes`, flags per layer) |
| `base_slab_off` | `n_layers * n_experts * base_expert_bytes` | Contiguous `64 B`-aligned expert payload slab |

For Qwen4-35B-A3B (`n_layers=40`, `n_experts=256`, `d_model=2048`, `d_ff=512`), `dir_bytes = 2,560 B` and `base_slab_off = 3,072 B`.

## 2. Per-Expert Role Order and Block Geometry

Each expert stores three roles in fixed order:
1. Role `0`: `gate_proj` (`[d_ff, d_model]`) -> `8,192` blocks of `128` elements
2. Role `1`: `up_proj` (`[d_ff, d_model]`) -> `8,192` blocks of `128` elements
3. Role `2`: `down_proj` (`[d_model, d_ff]`) -> `8,192` blocks of `128` elements

Each `128`-element block holds:
- **Codes:** `8 * kv` bytes (`2 * kv` `uint32_t` words) representing a circular `1024`-state `TQT-c2` trellis bitstream of length `L = 10 + kv` bits per pair step.
- **Scale:** `1` IEEE-754 binary16 (`FP16`) scale (`2` bytes), strictly positive and finite (`0x0001 <= h <= 0x7BFF`). NaN, Inf, zero, and negative scales are rejected by `mih1_writer.validate_mih1_file`.

Within each role, the codes array precedes the scales array, each padded to a `64`-byte boundary.

## 3. Supported `kv` Tiers (`Qwen4-35B-A3B`, `10,240` Experts)

| `kv` | Effective Expert bpw | Code Bytes / Block | Bytes / Expert | Total `MIH1` File Size | Total FP16 Scales |
| :---: | ---: | ---: | ---: | ---: | ---: |
| `4` | `2.125` | `32 B` | `835,584 B` | `8,556,383,232 B` (`7.969 GiB`) | `251,658,240` |
| `5` | `2.625` | `40 B` | `1,032,192 B` | `10,569,649,152 B` (`9.844 GiB`) | `251,658,240` |
| `6` | `3.125` | `48 B` | `1,228,800 B` | `12,582,915,072 B` (`11.719 GiB`) | `251,658,240` |
| `8` | `4.125` | `64 B` | `1,622,016 B` | `16,609,446,912 B` (`15.469 GiB`) | `251,658,240` |

## 4. Zero-LUT `TQT-c2` Decoding

Every adjacent weight pair `(w_0, w_1)` is reconstructed in registers with zero lookup tables:
1. Extract a `kv`-shifted sliding `32`-bit window `v` from the block's `2 * kv` `uint32_t` words.
2. Hash-mix: `x = v * hmul + hadd` where `hmul = 0x9E3779B1u << (32 - L)` and `hadd = 0x7F4A7C15u << (32 - L)`.
3. Project through two `LOP3.LUT` XOR-mask stages into two packed `FP16x2` values and sum with `add.rn.f16x2`.
4. Multiply by the block `FP16` scale after applying the normalized signed Walsh-Hadamard `H128` transform.

## 5. Reference Files

- `mih/mih1_writer.py`: Exact `MIH1` v1 header builder, stream writer, and full-scale validator.
- `mih/block_quant_dequant.py`: CPU reference `TQT-c2` LUT/RMS helpers and block quant/dequant utilities.
- `mih/mih7_ldlq.py`: Block-128 LDLQ feedback and batched per-expert metric encoding.
- `mih/fitq2_mih7_upgrades.py`: Two-sided Kronecker wavefront LDLQ for `down_proj` (crediting `FITQ 2.0`, Apache-2.0, Morrowmake).
- `cuda/mih7_tqt_encode.cu`: Standalone CUDA Viterbi encoder/decoder for `k = 1..8` (with `gpu_guard.hpp`, `tqt_sub4_core.hpp`, `tqt_sub4_enc_core.hpp`, and `mih60_gsq.hpp`).
