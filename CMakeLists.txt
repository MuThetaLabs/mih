cmake_minimum_required(VERSION 3.22)
project(tqt_flagship LANGUAGES CXX)

option(TQT_BUILD_CUDA "Build the CUDA libraries and device tests (OFF: the CPU-only host reference, no CUDA SDK needed)" ON)
set(TQT_CUDA_ARCH "native" CACHE STRING "CUDA architecture(s): native or a list such as 75;80;86;89;90;120")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)   # the shared libraries are loaded with ctypes (tests/gpu/)

# Host CPU bit-exact reference library (zero CUDA dependency; the TQT_FORBID_GPU=1 build)
add_library(tqt_ref_host SHARED csrc/ref_host.cpp)
target_include_directories(tqt_ref_host PUBLIC include)
if(NOT MSVC)
  target_compile_options(tqt_ref_host PRIVATE -O3 -ffp-contract=off)
endif()

if(TQT_BUILD_CUDA)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)

  function(tqt_cuda_lib name opts)
    add_library(${name} SHARED ${ARGN})
    target_include_directories(${name} PUBLIC include csrc)
    set_target_properties(${name} PROPERTIES CUDA_ARCHITECTURES "${TQT_CUDA_ARCH}")
    target_compile_options(${name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 ${opts}>)
  endfunction()

  # TQT-c2 weights: Viterbi encoder, decoder, Hadamard-dual fused GEMV
  tqt_cuda_lib(tqt_sub4 --fmad=false csrc/tqt_sub4_encode.cu csrc/tqt_sub4_decode.cu)
  tqt_cuda_lib(tqt_fgemv2 --fmad=false csrc/tqt_fgemv2.cu csrc/tqt_sub4_fused_gemv.cu)
  # TQT-KV attention: r2 kernel (C ABI launch_tqt_kv_dual_attn) and the r3 fused kernel (launch_tqt_kv_dual_attn_r3)
  tqt_cuda_lib(tqt_kv_dual_attn --use_fast_math=false csrc/tqt_kv_dual_attn.cu)
  tqt_cuda_lib(tqt_kv_dual_attn_r3 --use_fast_math=false csrc/tqt_kv_dual_attn_r3.cu)
  tqt_cuda_lib(fp16_gqa_flash_baseline --use_fast_math=false csrc/fp16_gqa_flash_baseline.cu)
  # TQT-KV 64-token open-block sealing (staging, mean centering, FP16 sink, rewind hydration)
  tqt_cuda_lib(tqt_kv_seal --use_fast_math=false csrc/kv_tqt_seal_r2.cu)

  # device test of the sealing kernels: KV_TQT_TEST_OK (exit 77 without a CUDA device)
  add_executable(kv_tqt_test tests/cuda/kv_tqt_test.cu)
  target_link_libraries(kv_tqt_test PRIVATE tqt_kv_seal)
  set_target_properties(kv_tqt_test PROPERTIES CUDA_ARCHITECTURES "${TQT_CUDA_ARCH}")

  # r3 parity: QI2_R3_PARITY PASS 24/24 (needs Python 3 + NumPy and an idle GPU)
  find_package(Python3 COMPONENTS Interpreter)
  if(Python3_FOUND)
    add_custom_target(tqt_kv_r3_parity
      COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/gpu/gpu_harness_r3.py parity
              --tqt-lib $<TARGET_FILE:tqt_kv_dual_attn_r3> --base-lib $<TARGET_FILE:fp16_gqa_flash_baseline>
              --out ${CMAKE_BINARY_DIR}/r3-parity
      DEPENDS tqt_kv_dual_attn_r3 fp16_gqa_flash_baseline
      WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/tests/gpu
      COMMENT "TQT-KV r3 parity (24 device checks)")
  endif()
endif()
