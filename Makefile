# Reproducible Makefile for TQT (CPU tests, audits, host reference, CUDA libraries and device tests)
PYTHON ?= python3
CXX ?= g++
NVCC ?= nvcc
CUDA_ARCH ?= native
BUILD_DIR ?= build
NVFLAGS = -O3 -std=c++17 -arch=$(CUDA_ARCH) -Iinclude -Icsrc

.PHONY: all cpu-test audit host-ref cuda kv-tqt-test r3-parity clean

all: cpu-test audit

# Offline CPU suite (no GPU, no CUDA SDK)
cpu-test:
	TQT_FORBID_GPU=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $(PYTHON) -B -m pytest -p no:cacheprovider -v tests/

audit:
	$(PYTHON) -B scripts/naming_audit.py
	$(PYTHON) -B scripts/lean_code_hash.py --check
	$(PYTHON) -B scripts/verify_manifest.py

host-ref:
	mkdir -p $(BUILD_DIR)
	$(CXX) -O3 -std=c++17 -ffp-contract=off -shared -fPIC -Iinclude csrc/ref_host.cpp -o $(BUILD_DIR)/libtqt_ref_host.so

cuda: host-ref
	$(NVCC) $(NVFLAGS) --fmad=false -shared -Xcompiler -fPIC csrc/tqt_sub4_encode.cu csrc/tqt_sub4_decode.cu -o $(BUILD_DIR)/libtqt_sub4.so
	$(NVCC) $(NVFLAGS) --fmad=false -shared -Xcompiler -fPIC csrc/tqt_fgemv2.cu csrc/tqt_sub4_fused_gemv.cu -o $(BUILD_DIR)/libtqt_fgemv2.so
	$(NVCC) $(NVFLAGS) --use_fast_math=false -shared -Xcompiler -fPIC csrc/tqt_kv_dual_attn.cu -o $(BUILD_DIR)/libtqt_kv_dual_attn.so
	$(NVCC) $(NVFLAGS) --use_fast_math=false -shared -Xcompiler -fPIC csrc/tqt_kv_dual_attn_r3.cu -o $(BUILD_DIR)/libtqt_kv_dual_attn_r3.so
	$(NVCC) $(NVFLAGS) --use_fast_math=false -shared -Xcompiler -fPIC csrc/fp16_gqa_flash_baseline.cu -o $(BUILD_DIR)/libfp16_gqa_flash_baseline.so
	$(NVCC) $(NVFLAGS) --use_fast_math=false -shared -Xcompiler -fPIC csrc/kv_tqt_seal_r2.cu -o $(BUILD_DIR)/libtqt_kv_seal.so

# Device tests (idle GPU)
kv-tqt-test:
	mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVFLAGS) --use_fast_math=false tests/cuda/kv_tqt_test.cu csrc/kv_tqt_seal_r2.cu -o $(BUILD_DIR)/kv_tqt_test
	./$(BUILD_DIR)/kv_tqt_test

r3-parity: cuda
	cd tests/gpu && $(PYTHON) -B gpu_harness_r3.py parity --tqt-lib ../../$(BUILD_DIR)/libtqt_kv_dual_attn_r3.so \
		--base-lib ../../$(BUILD_DIR)/libfp16_gqa_flash_baseline.so --out ../../$(BUILD_DIR)/r3-parity

clean:
	rm -rf $(BUILD_DIR)
