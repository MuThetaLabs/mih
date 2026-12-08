# License and attribution

**License:** Apache License, Version 2.0 (`Apache-2.0`). See [LICENSE](LICENSE) and [NOTICE](NOTICE). Copyright 2026 Landauer Lab.

## Prior art (credited first)

The following ideas come from these works. This repository implements and extends them; it does not claim them.

| # | Work | Authors / licence | What this repository uses |
|---|---|---|---|
| 1 | **SealKV** | Lijie Yang, Tri Dao, Ravi Netravali, Rajarshi Saha, Muhammed Fatih Balin (Dec 2026, `arXiv:2612.02036`) | Online trellis-coded KV compression, **open-block sealing** and CPTC. TQT-KV's 64-token open-block sealing follows SealKV |
| 2 | **tqLLM** | David Y. Tan and contributors (Apache-2.0, `github.com/turbo-tan/tqllm` @ `559f40f`) | The 4-bit TQT layout and the `c2` hash-mixing constants |
| 2 | **TQV-12 / TQT** | Scoobylolo | TQT formats |
| 3 | **QTIP** | Albert Tseng, Qingyao Sun, David Hou, Christopher De Sa (NeurIPS 2024) | Computed-codebook trellis quantization (`3INST` / `1MAD`) |
| 4 | **StreamingLLM** | Guangxuan Xiao et al. (2023 / ICLR 2024, `arXiv:2309.17453`) | Attention-sink tokens: TQT-KV keeps cells 0–63 in FP16 |
| 5 | **TensorLean** | Wei Qiang, Hao Yang, Lin Rong, Chen Gu (`arXiv:2612.05654`, Apache-2.0) | Lean 4 PTX opcode model |
| 6 | **Strata** | MIT, Copyright (c) 2026 Niko1221 and the Strata contributors | The serving engine whose fork hosted the TQT-KV kernels (see "Origin of each file") |
| 6 | **llama.cpp / ggml** | MIT, `github.com/ggml-org/llama.cpp` | Baseline engine and quantizers in the benchmarks |
| 6 | **BasinKV** | `github.com/zellige-ai/basinkv` | KV-cache ecosystem reference |
| 6 | **vLLM** | PagedAttention | The paged KV pool layout |

No upstream source file of tqLLM, TQV-12, QTIP, SealKV, StreamingLLM, TensorLean, llama.cpp, BasinKV or vLLM is included.

## Origin of each file

| Files | Origin |
|---|---|
| `include/tqt_*.hpp`, `include/ref_host.hpp`, `include/gpu_guard.hpp`, `csrc/tqt_sub4_*.cu`, `csrc/tqt_fgemv2.cu`, `csrc/ref_host.cpp`, `csrc/tqt_kv_dual_attn.cu` | Written for this project (TQT-c2 weights, TQT-KV r2 attention) |
| `csrc/tqt_kv_dual_attn_r3.cu`, `csrc/gqa_splitk_common.cuh`, `csrc/fp16_gqa_flash_baseline.cu`, `tests/gpu/*.py` | Written for this project (r3 fused TQT-KV attention, the FP16 split-K baseline and the parity / bench harness) |
| `include/kv_tqt.hpp`, `csrc/kv_tqt_seal_r2.cu` | Extracted from TQT-KV kernels written for a fork of **Strata** (MIT). Strata's own types were replaced by standalone ones (`tqt::TqtKvShapes`). The MIT notice below applies to any part derived from Strata |
| `python/tqt/*.py` | Written for this project |
| `lean/*.lean` | Written for this project (specifications and proofs; see `lean/VERIFICATION.md`) |
| `metal/*` | Written for this project (Apple M4 Metal ports) |

## Strata MIT notice

```
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Apache-2.0 includes an explicit patent grant for the contributions in this repository.
