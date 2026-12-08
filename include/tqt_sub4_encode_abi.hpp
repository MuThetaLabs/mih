/* tqt_sub4_encode_abi.hpp - C ABI of the TQT-sub4 GPU encoder (and the vendored decoder) for drop-in use from C/C++,
 * a PyTorch extension or ctypes (py/tqt_sub4_gpu.py).  Implemented in src/tqt_sub4_encode.cu; build the shared
 * library with RUN.md section 4.  Every entry point that would touch a GPU first calls the refusal guard
 * (include/gpu_guard.hpp): when invoked with TQT_FORBID_GPU=1 it returns TQT_SUB4_REFUSED before
 * any CUDA call.
 *
 * Format (TQT-c2, rotated): a block = 128 consecutive weights of a row-major tensor -> 8 * kv code bytes + one FP16
 * scale (bits, finite, TQT-CLAMP-1).  kv 4 / 5 / 6 = 2.125 / 2.625 / 3.125 bits per weight.  Output is bit-identical
 * to the CPU reference encode_block<kv, c2>(w, rot, n_cand) of tqt-sub4. */
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { TQT_SUB4_OK = 0, TQT_SUB4_CUDA_ERROR = 1, TQT_SUB4_BAD_ARG = 2, TQT_SUB4_REFUSED = 3 };

/* Encode n_blocks blocks of d_w (n_blocks * 128 float32, device memory).
 *   kv 4 / 5 / 6; n_cand 1..5 FP16 scale candidates (reference default 3); rot 1 = Hadamard rotation (the decoder
 *   below assumes 1); variant 0 = window values cached in registers (default), 1 = recomputed every step.
 *   d_codes: n_blocks * 8 * kv bytes; d_scales: n_blocks FP16 bit patterns; d_sse (binary64 plain-basis squared error
 *   per block) and d_path (trellis path cost) may be NULL.  grid 0 = automatic.  stream = cudaStream_t or NULL.
 *   Asynchronous on `stream`; err (may be NULL) receives a message on failure. */
int tqt_sub4_encode_cuda(int kv, int n_cand, int rot, int variant, const float* d_w, int64_t n_blocks,
                         uint8_t* d_codes, uint16_t* d_scales, double* d_sse, float* d_path, int grid, void* stream,
                         char* err, int errlen);

/* Decode (rotated format): n_blocks blocks -> 128 * n_blocks FP32 (out_bf16 = 0) or BF16 (out_bf16 = 1) weights.
 * Requires n_blocks % 8 == 0 and 16-byte aligned code / scale / output pointers (the vendored decode kernel). */
int tqt_sub4_decode_cuda(int kv, int out_bf16, const uint8_t* d_codes, const uint16_t* d_scales, int64_t n_blocks,
                         void* d_out, void* stream, char* err, int errlen);

int tqt_sub4_bytes_per_block(int kv);       /* 8 * kv, or -1 */
double tqt_sub4_code_rms(int kv);           /* RMS of the c2 code (host; the encoder's base-scale divisor) */
size_t tqt_sub4_encode_smem_bytes(int kv);  /* dynamic shared memory per CTA (back-pointer bit-planes) */
const char* tqt_sub4_abi_version(void);     /* "tqt-sub4-encode-abi-1" */

#ifdef __cplusplus
}
#endif
