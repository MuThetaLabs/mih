/* tqt_fgemv2_abi.hpp - C ABI of the r2 ("lean") fused TQT-c2 tensor-core GEMV.  Implemented in src/tqt_fgemv2.cu.
 * Structs (TqtGemvJob, TqtRotItem) and the FMA path / MoE combine are r1's (vendor/fused-r1/include/
 * tqt_fused_abi.hpp: tqt_fused_gemv_cuda with path FMA, tqt_fused_combine_cuda); r2 changes the TC path only:
 *   tqt_fgemv2_rotate_cuda  = r1 rotation, but xb in FRAGMENT ORDER (tqt_fgemv2_core.hpp xbf_index); xr32 / isig as r1
 *   tqt_fgemv2_tc_cuda      = the staged TC GEMV; same results as r1's TC path, bit for bit; cols % 512 == 0
 * Every entry point refuses (TQT_FUSED_REFUSED) when invoked with TQT_FORBID_GPU=1 before any CUDA call. */
#pragma once

#include "tqt_fused_abi.hpp"

#ifdef __cplusplus
extern "C" {
#endif

int tqt_fgemv2_rotate_cuda(const TqtRotItem* d_items, int nitems, int cols, int ntok, int act, void* stream, char* err,
                           int errlen);
int tqt_fgemv2_tc_cuda(int kv, const TqtGemvJob* d_jobs, int njobs, int rows, int cols, int ntok, void* stream, char* err,
                       int errlen);
const char* tqt_fgemv2_abi_version(void); /* "tqt-fgemv2-abi-1" */

#ifdef __cplusplus
}
#endif
