/* tqt_fused_abi.hpp - C ABI of the fused TQT-c2 GEMV (y = W x without materializing W) and its MoE building blocks.
 * Implemented in src/tqt_sub4_fused_gemv.cu.  Every entry point first calls the refusal guard
 * (include/gpu_guard.hpp): when invoked with TQT_FORBID_GPU=1 it returns TQT_FUSED_REFUSED
 * before any CUDA call.  All calls are asynchronous on `stream` (cudaStream_t or NULL).
 *
 * Weights: a role W (rows x cols, row-major, cols % 128 == 0, rows % 16 == 0) in TQT-c2 (rotated) format: block
 * b = row * (cols / 128) + cb holds weights W[row][128 cb .. 128 cb + 127]: 8 kv code bytes at codes + 8 kv b and one
 * FP16 scale at scales[b].  kv 4 / 5 / 6 / 8 = 2.125 / 2.625 / 3.125 / 4.125 bpw.
 * Inputs: x for up to 4 tokens, [ntok][cols] FP32.  One rotation per input vector produces its dual form:
 *   xr32  [4][cols] FP32  x_rot = c H D x per 128-block (FMA path)           (rows >= ntok: zero)
 *   xb    [cols/128][8][128] FP16 bits: column 2 t = hi, 2 t + 1 = lo of sigma x_rot for token t (TC path)
 *   isig  [4][cols/128] FP32 = 1 / sigma (powers of two; 0 for tokens >= ntok)
 * Output: y [ntok][rows] FP32. */
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { TQT_FUSED_OK = 0, TQT_FUSED_CUDA_ERROR = 1, TQT_FUSED_BAD_ARG = 2, TQT_FUSED_REFUSED = 3 };
enum { TQT_FUSED_PATH_FMA = 0, TQT_FUSED_PATH_TC = 1 };

/* one role GEMV of a batched launch (all jobs of a launch share rows, cols, ntok) */
typedef struct {
    const uint8_t* codes;
    const uint16_t* scales;
    const float* xr32;    /* FMA path input */
    const uint16_t* xb;   /* TC path input (16-byte aligned) */
    const float* isig;    /* TC path */
    float* y;             /* [ntok][rows] */
} TqtGemvJob;

/* one input to rotate: act = 0: x = in[t][c]; act = 1: x = SiLU(in[t][c]) * in2[t][c] (MoE gate / up -> down input) */
typedef struct {
    const float* in;
    const float* in2;
    float* xr32;
    uint16_t* xb;
    float* isig;
} TqtRotItem;

/* d_items: device array of nitems items, all with `cols` columns and `ntok` (1..4) tokens */
int tqt_fused_rotate_cuda(const TqtRotItem* d_items, int nitems, int cols, int ntok, int act, void* stream, char* err,
                          int errlen);

/* d_jobs: device array of njobs jobs; path TQT_FUSED_PATH_FMA or _TC; kv 4 / 5 / 6 / 8; ntok 1..4 */
int tqt_fused_gemv_cuda(int kv, int path, const TqtGemvJob* d_jobs, int njobs, int rows, int cols, int ntok,
                        void* stream, char* err, int errlen);

/* MoE combine: y[t][r] = sum_k w[t * topk + k] * src[t * topk + k][t * rows + r]  (src = device array of pointers) */
int tqt_fused_combine_cuda(const float* const* d_src, const float* d_w, int ntok, int topk, int rows, float* d_y,
                           void* stream, char* err, int errlen);

const char* tqt_fused_abi_version(void); /* "tqt-fused-gemv-abi-1" */

#ifdef __cplusplus
}
#endif
