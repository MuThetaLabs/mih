// TQT-KV (QI2) Native Apple Silicon Metal Host Runner (Objective-C++ / Metal.framework)
// Clean-room implementation, Apache License 2.0 (see NOTICE).
//
// Attribution:
//   - Original 4-bit TQT format & c2 constants: tqLLM (David Y. Tan & contributors, Apache-2.0)
//     and TQV-12 / TQT (Scoobylolo).
//   - Bit-shift trellis & computed-codebook foundations: QTIP (Tseng et al., 2024).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct RotQueryParams {
    uint32_t total_blocks;
};

struct AttnParams {
    uint32_t n_q_heads;
    uint32_t n_kv_heads;
    uint32_t gqa_ratio;
    uint32_t T;
    uint32_t page_size;
    uint32_t page_shift;
    uint32_t n_pages;
    uint32_t n_splits;
    uint32_t has_page_bias;
    uint32_t has_v_lsa;
    uint32_t v_lsa_rank;
    float    softmax_scale;
};

static uint32_t ctz_u32(uint32_t x) {
    return (x == 0u) ? 0u : (uint32_t)__builtin_ctz(x);
}

static bool read_file_bytes(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    std::streamsize sz = f.tellg();
    if (sz < 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize((size_t)sz);
    return sz == 0 || (bool)f.read((char*)out.data(), sz);
}

static bool write_file_bytes(const std::string& path, const void* data, size_t nbytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    return nbytes == 0 || (bool)f.write((const char*)data, (std::streamsize)nbytes);
}

static uint64_t xorshift64(uint64_t& state) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

static uint16_t f32_to_f16_bits(float val) {
    __fp16 h = (__fp16)val;
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

static double median_double(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

struct MetalCtx {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib_safe = nil;
    id<MTLLibrary> lib_fast = nil;

    bool init(const std::string& metal_path) {
        device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::cerr << "ERROR: No Metal device found.\n";
            return false;
        }
        queue = [device newCommandQueue];
        if (!queue) {
            std::cerr << "ERROR: Failed to create MTLCommandQueue.\n";
            return false;
        }
        NSError* err = nil;
        NSString* nsPath = [NSString stringWithUTF8String:metal_path.c_str()];
        NSString* src = [NSString stringWithContentsOfFile:nsPath encoding:NSUTF8StringEncoding error:&err];
        if (!src) {
            std::cerr << "ERROR: Could not read " << metal_path << "\n";
            return false;
        }

        MTLCompileOptions* optSafe = [[MTLCompileOptions alloc] init];
        optSafe.mathMode = MTLMathModeSafe;
        optSafe.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        lib_safe = [device newLibraryWithSource:src options:optSafe error:&err];
        if (!lib_safe) {
            std::cerr << "ERROR: Metal compile (safe) failed:\n"
                      << (err ? err.localizedDescription.UTF8String : "unknown") << "\n";
            return false;
        }

        MTLCompileOptions* optFast = [[MTLCompileOptions alloc] init];
        optFast.mathMode = MTLMathModeFast;
        lib_fast = [device newLibraryWithSource:src options:optFast error:&err];
        if (!lib_fast) {
            std::cerr << "ERROR: Metal compile (fast) failed:\n"
                      << (err ? err.localizedDescription.UTF8String : "unknown") << "\n";
            return false;
        }
        return true;
    }

    id<MTLComputePipelineState> pipeline(const std::string& name, bool safe_math) {
        id<MTLLibrary> lib = safe_math ? lib_safe : lib_fast;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
        if (!fn) {
            std::cerr << "ERROR: Function not found: " << name << "\n";
            return nil;
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            std::cerr << "ERROR: Pipeline error for " << name << ": "
                      << (err ? err.localizedDescription.UTF8String : "unknown") << "\n";
            return nil;
        }
        return pso;
    }
};

static uint32_t choose_splits(uint32_t T, uint32_t n_kv_heads) {
    // Target ~64..256 Stage-1 threadgroups on 10-core Apple M4, >= 64 tokens per split when possible
    uint32_t max_by_t = std::max(1u, T / 64u);
    uint32_t target = (T <= 4096u) ? 32u : ((T <= 16384u) ? 64u : 128u);
    (void)n_kv_heads;
    return std::min(target, max_by_t);
}

static int cmd_info(MetalCtx& ctx) {
    printf("Metal Device: %s\n", ctx.device.name.UTF8String);
    printf("Has Unified Memory: %s\n", ctx.device.hasUnifiedMemory ? "YES" : "NO");
    printf("Recommended Max Working Set: %.2f GiB\n",
           (double)ctx.device.recommendedMaxWorkingSetSize / (1024.0 * 1024.0 * 1024.0));
    printf("Max Threadgroup Memory: %lu B\n", (unsigned long)ctx.device.maxThreadgroupMemoryLength);
    return 0;
}

static int cmd_attn(
    MetalCtx& ctx, int kv, uint32_t nq, uint32_t nkv, uint32_t T, uint32_t page_size,
    uint32_t n_splits, uint32_t has_bias, uint32_t has_vlsa, uint32_t vlsa_rank, float scale,
    const std::string& q_path, const std::string& kc_path, const std::string& ks_path,
    const std::string& vc_path, const std::string& vs_path,
    const std::string& pb_path, const std::string& vl_path,
    const std::string& vm_path, const std::string& vb_path,
    const std::string& out_path
) {
    std::vector<uint8_t> q_b, kc_b, ks_b, vc_b, vs_b, pb_b, vl_b, vm_b, vb_b;
    if (!read_file_bytes(q_path, q_b) || !read_file_bytes(kc_path, kc_b) ||
        !read_file_bytes(ks_path, ks_b) || !read_file_bytes(vc_path, vc_b) ||
        !read_file_bytes(vs_path, vs_b)) {
        std::cerr << "ERROR: Failed to read core attention input files.\n";
        return 1;
    }
    if (has_bias && !read_file_bytes(pb_path, pb_b)) {
        std::cerr << "ERROR: Failed to read page_bias.\n";
        return 1;
    }
    if (has_vlsa && (!read_file_bytes(vl_path, vl_b) || !read_file_bytes(vm_path, vm_b) ||
                     !read_file_bytes(vb_path, vb_b))) {
        std::cerr << "ERROR: Failed to read v_lsa buffers.\n";
        return 1;
    }

    const uint32_t splits = (n_splits > 0) ? n_splits : choose_splits(T, nkv);
    const uint32_t n_pages = (T + page_size - 1u) / page_size;
    AttnParams ap{nq, nkv, nq / nkv, T, page_size, ctz_u32(page_size), n_pages, splits, has_bias, has_vlsa, vlsa_rank, scale};
    RotQueryParams rp{nq * 2u};

    auto make_buf = [&](const std::vector<uint8_t>& v, size_t min_len = 16) -> id<MTLBuffer> {
        if (v.empty()) return [ctx.device newBufferWithLength:min_len options:MTLResourceStorageModeShared];
        return [ctx.device newBufferWithBytes:v.data() length:v.size() options:MTLResourceStorageModeShared];
    };

    id<MTLBuffer> bufQ = make_buf(q_b);
    id<MTLBuffer> bufQrot = [ctx.device newBufferWithLength:q_b.size() options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufKC = make_buf(kc_b);
    id<MTLBuffer> bufKS = make_buf(ks_b);
    id<MTLBuffer> bufVC = make_buf(vc_b);
    id<MTLBuffer> bufVS = make_buf(vs_b);
    id<MTLBuffer> bufPB = make_buf(pb_b);
    id<MTLBuffer> bufVL = make_buf(vl_b);
    id<MTLBuffer> bufVM = make_buf(vm_b);
    id<MTLBuffer> bufVB = make_buf(vb_b);

    const size_t n_ps = (size_t)nq * splits;
    id<MTLBuffer> bufPM = [ctx.device newBufferWithLength:n_ps * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufPL = [ctx.device newBufferWithLength:n_ps * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufPA = [ctx.device newBufferWithLength:n_ps * 256 * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufPLat = [ctx.device newBufferWithLength:std::max<size_t>(16, n_ps * 32 * sizeof(float))
                                                    options:MTLResourceStorageModeShared];
    const size_t out_bytes = (size_t)nq * 256 * sizeof(float);
    id<MTLBuffer> bufOut = [ctx.device newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];

    id<MTLComputePipelineState> psoRot = ctx.pipeline("tqt_kv_rotate_query", true);
    id<MTLComputePipelineState> psoS1  = ctx.pipeline("tqt_kv_splitk_stage1_kv" + std::to_string(kv), false);
    id<MTLComputePipelineState> psoS2  = ctx.pipeline("tqt_kv_splitk_stage2_combine", true);
    if (!psoRot || !psoS1 || !psoS2) return 1;

    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:psoRot];
        [enc setBuffer:bufQ offset:0 atIndex:0];
        [enc setBuffer:bufQrot offset:0 atIndex:1];
        [enc setBytes:&rp length:sizeof(rp) atIndex:2];
        NSUInteger n_tg = (rp.total_blocks + 3) / 4;
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:psoS1];
        [enc setBuffer:bufQrot offset:0 atIndex:0];
        [enc setBuffer:bufKC offset:0 atIndex:1];
        [enc setBuffer:bufKS offset:0 atIndex:2];
        [enc setBuffer:bufVC offset:0 atIndex:3];
        [enc setBuffer:bufVS offset:0 atIndex:4];
        [enc setBuffer:bufPB offset:0 atIndex:5];
        [enc setBuffer:bufVL offset:0 atIndex:6];
        [enc setBuffer:bufPM offset:0 atIndex:7];
        [enc setBuffer:bufPL offset:0 atIndex:8];
        [enc setBuffer:bufPA offset:0 atIndex:9];
        [enc setBuffer:bufPLat offset:0 atIndex:10];
        [enc setBytes:&ap length:sizeof(ap) atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(splits, nkv, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:psoS2];
        [enc setBuffer:bufPM offset:0 atIndex:0];
        [enc setBuffer:bufPL offset:0 atIndex:1];
        [enc setBuffer:bufPA offset:0 atIndex:2];
        [enc setBuffer:bufPLat offset:0 atIndex:3];
        [enc setBuffer:bufVM offset:0 atIndex:4];
        [enc setBuffer:bufVB offset:0 atIndex:5];
        [enc setBuffer:bufOut offset:0 atIndex:6];
        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(nq, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) {
        std::cerr << "ERROR: Metal execution failed: " << cb.error.localizedDescription.UTF8String << "\n";
        return 1;
    }
    return write_file_bytes(out_path, bufOut.contents, out_bytes) ? 0 : 1;
}

static int cmd_fp16_attn(
    MetalCtx& ctx, uint32_t nq, uint32_t nkv, uint32_t T, uint32_t n_splits, float scale,
    const std::string& q_path, const std::string& k_path, const std::string& v_path,
    const std::string& out_path
) {
    std::vector<uint8_t> q_b, k_b, v_b;
    if (!read_file_bytes(q_path, q_b) || !read_file_bytes(k_path, k_b) || !read_file_bytes(v_path, v_b)) {
        std::cerr << "ERROR: Failed to read FP16 attn inputs.\n";
        return 1;
    }
    const uint32_t splits = (n_splits > 0) ? n_splits : choose_splits(T, nkv);
    AttnParams ap{nq, nkv, nq / nkv, T, 64u, 6u, (T + 63u) / 64u, splits, 0u, 0u, 0u, scale};

    id<MTLBuffer> bufQ = [ctx.device newBufferWithBytes:q_b.data() length:q_b.size() options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufK = [ctx.device newBufferWithBytes:k_b.data() length:k_b.size() options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufV = [ctx.device newBufferWithBytes:v_b.data() length:v_b.size() options:MTLResourceStorageModeShared];
    const size_t n_ps = (size_t)nq * splits;
    id<MTLBuffer> bufPM = [ctx.device newBufferWithLength:n_ps * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufPL = [ctx.device newBufferWithLength:n_ps * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufPA = [ctx.device newBufferWithLength:n_ps * 256 * sizeof(float) options:MTLResourceStorageModeShared];
    const size_t out_bytes = (size_t)nq * 256 * sizeof(float);
    id<MTLBuffer> bufOut = [ctx.device newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];

    id<MTLComputePipelineState> psoS1 = ctx.pipeline("fp16_gqa_splitk_stage1", false);
    id<MTLComputePipelineState> psoS2 = ctx.pipeline("fp16_splitk_stage2_combine", true);
    if (!psoS1 || !psoS2) return 1;

    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:psoS1];
    [enc setBuffer:bufQ offset:0 atIndex:0];
    [enc setBuffer:bufK offset:0 atIndex:1];
    [enc setBuffer:bufV offset:0 atIndex:2];
    [enc setBuffer:bufPM offset:0 atIndex:3];
    [enc setBuffer:bufPL offset:0 atIndex:4];
    [enc setBuffer:bufPA offset:0 atIndex:5];
    [enc setBytes:&ap length:sizeof(ap) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(splits, nkv, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:psoS2];
    [enc setBuffer:bufPM offset:0 atIndex:0];
    [enc setBuffer:bufPL offset:0 atIndex:1];
    [enc setBuffer:bufPA offset:0 atIndex:2];
    [enc setBuffer:bufOut offset:0 atIndex:3];
    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(nq, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) return 1;
    return write_file_bytes(out_path, bufOut.contents, out_bytes) ? 0 : 1;
}

struct KvBenchRow {
    uint32_t T;
    std::string arm;
    int kv;
    bool use_lsa;
    uint32_t n_splits;
    size_t layer_bytes;
    double us_per_layer;
    double ms_10layers;
    double eff_gb_s;
    double pct_120gbs;
    double speedup_vs_fp16;
};

static int cmd_bench(MetalCtx& ctx, int repeats, uint32_t forced_splits, const std::string& json_out) {
    const uint32_t nq = 16, nkv = 2, D = 256, page_size = 64, lsa_rank = 32;
    const float softmax_scale = 1.0f / std::sqrt((float)D);
    constexpr double kM4PeakGBs = 120.0;
    const std::vector<uint32_t> seq_lens = {4096, 16384, 65536, 131072, 262144};

    printf("=== Apple Silicon M4 Metal TQT-KV (QI2) GQA Split-K FlashDecoding Benchmark ===\n");
    printf("Device: %s | Unified Memory: %s | Qwen4 GQA: n_q=%u, n_kv=%u (G=8), D=%u\n",
           ctx.device.name.UTF8String, ctx.device.hasUnifiedMemory ? "YES" : "NO", nq, nkv, D);
    printf("Cold-DRAM streaming pool >= 64 MiB (bypasses M4 8 MiB SLC); median of %d GPUStartTime..GPUEndTime repeats\n\n",
           repeats);

    id<MTLComputePipelineState> psoRot = ctx.pipeline("tqt_kv_rotate_query", true);
    id<MTLComputePipelineState> psoS1_4 = ctx.pipeline("tqt_kv_splitk_stage1_kv4", false);
    id<MTLComputePipelineState> psoS1_5 = ctx.pipeline("tqt_kv_splitk_stage1_kv5", false);
    id<MTLComputePipelineState> psoS2 = ctx.pipeline("tqt_kv_splitk_stage2_combine", true);
    id<MTLComputePipelineState> psoFP16_1 = ctx.pipeline("fp16_gqa_splitk_stage1", false);
    id<MTLComputePipelineState> psoFP16_2 = ctx.pipeline("fp16_splitk_stage2_combine", true);
    if (!psoRot || !psoS1_4 || !psoS1_5 || !psoS2 || !psoFP16_1 || !psoFP16_2) return 1;

    // Shared query & output buffers
    id<MTLBuffer> bufQ = [ctx.device newBufferWithLength:(size_t)nq * D * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufQrot = [ctx.device newBufferWithLength:(size_t)nq * D * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufOut = [ctx.device newBufferWithLength:(size_t)nq * D * sizeof(float) options:MTLResourceStorageModeShared];
    uint64_t rng = 0xCAFEBABE20261205ULL;
    float* qptr = (float*)bufQ.contents;
    for (size_t i = 0; i < (size_t)nq * D; ++i) {
        qptr[i] = ((float)(int64_t)(xorshift64(rng) & 0xFFFF) - 32768.0f) * 1e-4f;
    }

    // Max Split-K partials (up to 256 splits)
    const size_t max_ps = (size_t)nq * 256;
    id<MTLBuffer> bufPM = [ctx.device newBufferWithLength:max_ps * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufPL = [ctx.device newBufferWithLength:max_ps * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufPA = [ctx.device newBufferWithLength:max_ps * D * sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufPLat = [ctx.device newBufferWithLength:max_ps * 32 * sizeof(float) options:MTLResourceStorageModeShared];

    // Static LSA subspace buffers (small: 32 KiB per layer)
    id<MTLBuffer> bufVM = [ctx.device newBufferWithLength:(size_t)nkv * D * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufVB = [ctx.device newBufferWithLength:(size_t)nkv * D * lsa_rank * 2 options:MTLResourceStorageModeShared];
    std::memset(bufVM.contents, 0, bufVM.length);
    std::memset(bufVB.contents, 0, bufVB.length);

    std::vector<KvBenchRow> rows;

    for (uint32_t T : seq_lens) {
        const uint32_t splits = (forced_splits > 0) ? forced_splits : choose_splits(T, nkv);
        const uint32_t n_pages = (T + page_size - 1u) / page_size;
        const size_t target_pool_bytes = 64ULL * 1024ULL * 1024ULL;

        // 1. Measure Apples-to-Apples GQA-Grouped Split-K FP16 Baseline FIRST (to compute speedups)
        double fp16_us = 0.0;
        {
            const size_t half_kv_bytes = (size_t)nkv * T * D * 2;  // K or V alone
            const size_t layer_bytes = 2 * half_kv_bytes;
            const size_t n_pool = std::max<size_t>(1, (target_pool_bytes + layer_bytes - 1) / layer_bytes);
            const size_t n_disp = std::max<size_t>(n_pool, (T <= 16384u) ? 16u : 4u);

            id<MTLBuffer> bufK = [ctx.device newBufferWithLength:n_pool * half_kv_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufV = [ctx.device newBufferWithLength:n_pool * half_kv_bytes options:MTLResourceStorageModeShared];
            std::memset(bufK.contents, 0x38, bufK.length);  // finite FP16 ~0.5
            std::memset(bufV.contents, 0x34, bufV.length);  // finite FP16 ~0.25

            AttnParams ap{nq, nkv, nq / nkv, T, page_size, ctz_u32(page_size), n_pages, splits, 0u, 0u, 0u, softmax_scale};

            // Warmup
            {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (size_t i = 0; i < std::min<size_t>(n_pool, 4); ++i) {
                    [enc setComputePipelineState:psoFP16_1];
                    [enc setBuffer:bufQ offset:0 atIndex:0];
                    [enc setBuffer:bufK offset:i * half_kv_bytes atIndex:1];
                    [enc setBuffer:bufV offset:i * half_kv_bytes atIndex:2];
                    [enc setBuffer:bufPM offset:0 atIndex:3];
                    [enc setBuffer:bufPL offset:0 atIndex:4];
                    [enc setBuffer:bufPA offset:0 atIndex:5];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(splits, nkv, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:psoFP16_2];
                    [enc setBuffer:bufPM offset:0 atIndex:0];
                    [enc setBuffer:bufPL offset:0 atIndex:1];
                    [enc setBuffer:bufPA offset:0 atIndex:2];
                    [enc setBuffer:bufOut offset:0 atIndex:3];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(nq, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            std::vector<double> samples;
            for (int r = 0; r < repeats; ++r) {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (size_t i = 0; i < n_disp; ++i) {
                    size_t slot = i % n_pool;
                    [enc setComputePipelineState:psoFP16_1];
                    [enc setBuffer:bufQ offset:0 atIndex:0];
                    [enc setBuffer:bufK offset:slot * half_kv_bytes atIndex:1];
                    [enc setBuffer:bufV offset:slot * half_kv_bytes atIndex:2];
                    [enc setBuffer:bufPM offset:0 atIndex:3];
                    [enc setBuffer:bufPL offset:0 atIndex:4];
                    [enc setBuffer:bufPA offset:0 atIndex:5];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(splits, nkv, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc setComputePipelineState:psoFP16_2];
                    [enc setBuffer:bufPM offset:0 atIndex:0];
                    [enc setBuffer:bufPL offset:0 atIndex:1];
                    [enc setBuffer:bufPA offset:0 atIndex:2];
                    [enc setBuffer:bufOut offset:0 atIndex:3];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(nq, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                samples.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / (double)n_disp);
            }
            fp16_us = median_double(samples);
            double gbs = (double)layer_bytes / (fp16_us * 1e3);
            rows.push_back({
                T, "Split-K FP16 Baseline", 0, false, splits, layer_bytes,
                fp16_us, fp16_us * 10.0 / 1000.0, gbs, 100.0 * gbs / kM4PeakGBs, 1.0
            });
        }

        // 2. Measure TQT-KV KV=4 (2.125 bpw) & KV=5 (2.625 bpw), both LSA-off and LSA-32
        for (int kv : {4, 5}) {
            id<MTLComputePipelineState> psoS1 = (kv == 4) ? psoS1_4 : psoS1_5;
            const size_t code_one_bytes  = (size_t)nkv * T * 2 * (8 * kv);
            const size_t scale_one_bytes = (size_t)nkv * T * 2 * 2;
            const size_t base_layer_bytes = 2 * (code_one_bytes + scale_one_bytes);
            const size_t n_pool = std::max<size_t>(2, (target_pool_bytes + base_layer_bytes - 1) / base_layer_bytes);
            const size_t n_disp = std::max<size_t>(n_pool, (T <= 16384u) ? 32u : 8u);

            id<MTLBuffer> bufKC = [ctx.device newBufferWithLength:n_pool * code_one_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufKS = [ctx.device newBufferWithLength:n_pool * scale_one_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufVC = [ctx.device newBufferWithLength:n_pool * code_one_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufVS = [ctx.device newBufferWithLength:n_pool * scale_one_bytes options:MTLResourceStorageModeShared];

            // Fill deterministic codewords + valid finite FP16 scales
            uint32_t* kcp = (uint32_t*)bufKC.contents;
            uint32_t* vcp = (uint32_t*)bufVC.contents;
            size_t nu32 = (n_pool * code_one_bytes) / 4;
            for (size_t i = 0; i < nu32; ++i) {
                kcp[i] = (uint32_t)xorshift64(rng);
                vcp[i] = (uint32_t)xorshift64(rng);
            }
            uint16_t sc16 = f32_to_f16_bits(0.125f);
            uint16_t* ksp = (uint16_t*)bufKS.contents;
            uint16_t* vsp = (uint16_t*)bufVS.contents;
            size_t ns16 = (n_pool * scale_one_bytes) / 2;
            for (size_t i = 0; i < ns16; ++i) { ksp[i] = sc16; vsp[i] = sc16; }

            // Optional LSA-32 per-page bias & Value latents
            const size_t pb_bytes = (size_t)nq * n_pages * sizeof(float);
            const size_t vl_bytes = (size_t)nkv * n_pages * lsa_rank * 2;
            id<MTLBuffer> bufPB = [ctx.device newBufferWithLength:pb_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> bufVL = [ctx.device newBufferWithLength:vl_bytes options:MTLResourceStorageModeShared];
            std::memset(bufPB.contents, 0, pb_bytes);
            std::memset(bufVL.contents, 0, vl_bytes);

            for (bool use_lsa : {false, true}) {
                const size_t lsa_extra = use_lsa
                    ? (2 * ((size_t)nkv * (D * 2 + D * lsa_rank * 2) + vl_bytes))
                    : 0;
                const size_t layer_bytes = base_layer_bytes + lsa_extra;
                AttnParams ap{nq, nkv, nq / nkv, T, page_size, ctz_u32(page_size), n_pages, splits,
                              use_lsa ? 1u : 0u, use_lsa ? 1u : 0u, use_lsa ? lsa_rank : 0u, softmax_scale};
                RotQueryParams rp{nq * 2u};
                const NSUInteger n_tg_rot = (rp.total_blocks + 3) / 4;

                // Warmup
                {
                    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (size_t i = 0; i < std::min<size_t>(n_pool, 4); ++i) {
                        [enc setComputePipelineState:psoRot];
                        [enc setBuffer:bufQ offset:0 atIndex:0];
                        [enc setBuffer:bufQrot offset:0 atIndex:1];
                        [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(n_tg_rot, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:psoS1];
                        [enc setBuffer:bufQrot offset:0 atIndex:0];
                        [enc setBuffer:bufKC offset:i * code_one_bytes atIndex:1];
                        [enc setBuffer:bufKS offset:i * scale_one_bytes atIndex:2];
                        [enc setBuffer:bufVC offset:i * code_one_bytes atIndex:3];
                        [enc setBuffer:bufVS offset:i * scale_one_bytes atIndex:4];
                        [enc setBuffer:bufPB offset:0 atIndex:5];
                        [enc setBuffer:bufVL offset:0 atIndex:6];
                        [enc setBuffer:bufPM offset:0 atIndex:7];
                        [enc setBuffer:bufPL offset:0 atIndex:8];
                        [enc setBuffer:bufPA offset:0 atIndex:9];
                        [enc setBuffer:bufPLat offset:0 atIndex:10];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:11];
                        [enc dispatchThreadgroups:MTLSizeMake(splits, nkv, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc setComputePipelineState:psoS2];
                        [enc setBuffer:bufPM offset:0 atIndex:0];
                        [enc setBuffer:bufPL offset:0 atIndex:1];
                        [enc setBuffer:bufPA offset:0 atIndex:2];
                        [enc setBuffer:bufPLat offset:0 atIndex:3];
                        [enc setBuffer:bufVM offset:0 atIndex:4];
                        [enc setBuffer:bufVB offset:0 atIndex:5];
                        [enc setBuffer:bufOut offset:0 atIndex:6];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(nq, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }

                std::vector<double> samples;
                for (int r = 0; r < repeats; ++r) {
                    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    for (size_t i = 0; i < n_disp; ++i) {
                        size_t slot = i % n_pool;
                        [enc setComputePipelineState:psoRot];
                        [enc setBuffer:bufQ offset:0 atIndex:0];
                        [enc setBuffer:bufQrot offset:0 atIndex:1];
                        [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(n_tg_rot, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:psoS1];
                        [enc setBuffer:bufQrot offset:0 atIndex:0];
                        [enc setBuffer:bufKC offset:slot * code_one_bytes atIndex:1];
                        [enc setBuffer:bufKS offset:slot * scale_one_bytes atIndex:2];
                        [enc setBuffer:bufVC offset:slot * code_one_bytes atIndex:3];
                        [enc setBuffer:bufVS offset:slot * scale_one_bytes atIndex:4];
                        [enc setBuffer:bufPB offset:0 atIndex:5];
                        [enc setBuffer:bufVL offset:0 atIndex:6];
                        [enc setBuffer:bufPM offset:0 atIndex:7];
                        [enc setBuffer:bufPL offset:0 atIndex:8];
                        [enc setBuffer:bufPA offset:0 atIndex:9];
                        [enc setBuffer:bufPLat offset:0 atIndex:10];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:11];
                        [enc dispatchThreadgroups:MTLSizeMake(splits, nkv, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc setComputePipelineState:psoS2];
                        [enc setBuffer:bufPM offset:0 atIndex:0];
                        [enc setBuffer:bufPL offset:0 atIndex:1];
                        [enc setBuffer:bufPA offset:0 atIndex:2];
                        [enc setBuffer:bufPLat offset:0 atIndex:3];
                        [enc setBuffer:bufVM offset:0 atIndex:4];
                        [enc setBuffer:bufVB offset:0 atIndex:5];
                        [enc setBuffer:bufOut offset:0 atIndex:6];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(nq, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    samples.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / (double)n_disp);
                }

                double us = median_double(samples);
                // Effective DRAM bytes read per layer (codes + scales + optional page_bias/v_latents)
                double dram_bytes = (double)base_layer_bytes + (use_lsa ? (double)(pb_bytes + vl_bytes) : 0.0);
                double gbs = dram_bytes / (us * 1e3);
                std::string label = (use_lsa ? "LSA-32 + TQT-KV " : "TQT-KV ") +
                                    std::string(kv == 4 ? "2.125 (KV=4)" : "2.625 (KV=5)");
                rows.push_back({
                    T, label, kv, use_lsa, splits, layer_bytes,
                    us, us * 10.0 / 1000.0, gbs, 100.0 * gbs / kM4PeakGBs, fp16_us / us
                });
            }
        }
    }

    printf("%7s | %-28s | %3s | %8s | %9s | %9s | %8s | %6s | %7s\n",
           "Seq T", "Arm", "S", "KV MiB", "us/layer", "10L ms", "Eff GB/s", "%120GB", "vs FP16");
    printf("--------+------------------------------+-----+----------+-----------+-----------+----------+--------+--------\n");
    for (const auto& r : rows) {
        printf("%7u | %-28s | %3u | %8.2f | %9.2f | %9.3f | %8.2f | %5.1f%% | %6.2fx\n",
               r.T, r.arm.c_str(), r.n_splits, (double)r.layer_bytes / (1024.0 * 1024.0),
               r.us_per_layer, r.ms_10layers, r.eff_gb_s, r.pct_120gbs, r.speedup_vs_fp16);
    }

    if (!json_out.empty()) {
        std::ofstream jf(json_out, std::ios::trunc);
        jf << "{\n  \"device\": \"" << ctx.device.name.UTF8String << "\",\n  \"results\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& r = rows[i];
            jf << "    {\"T\": " << r.T << ", \"arm\": \"" << r.arm << "\", \"kv\": " << r.kv
               << ", \"use_lsa\": " << (r.use_lsa ? "true" : "false")
               << ", \"n_splits\": " << r.n_splits << ", \"layer_bytes\": " << r.layer_bytes
               << ", \"us_per_layer\": " << r.us_per_layer << ", \"ms_10layers\": " << r.ms_10layers
               << ", \"eff_gb_s\": " << r.eff_gb_s << ", \"pct_120gbs\": " << r.pct_120gbs
               << ", \"speedup_vs_fp16\": " << r.speedup_vs_fp16 << "}"
               << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
    }
    return 0;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 2) {
            std::cerr << "Usage: tqt_kv_metal_runner <info|attn|fp16-attn|bench> [options]\n";
            return 1;
        }
        std::string cmd = argv[1];
        std::string metal_path = "metal/tqt_kv_metal.metal";
        int kv = 4, repeats = 15;
        uint32_t nq = 16, nkv = 2, T = 256, page_size = 64, splits = 0;
        uint32_t has_bias = 0, has_vlsa = 0, vlsa_rank = 32;
        float scale = 1.0f / 16.0f;
        std::string q_path, kc_path, ks_path, vc_path, vs_path, pb_path, vl_path, vm_path, vb_path, out_path, json_out;

        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) { std::cerr << "Missing arg after " << a << "\n"; std::exit(1); }
                return argv[++i];
            };
            if (a == "--metal") metal_path = next();
            else if (a == "--kv") kv = std::stoi(next());
            else if (a == "--nq") nq = (uint32_t)std::stoul(next());
            else if (a == "--nkv") nkv = (uint32_t)std::stoul(next());
            else if (a == "--T") T = (uint32_t)std::stoul(next());
            else if (a == "--page-size") page_size = (uint32_t)std::stoul(next());
            else if (a == "--splits") splits = (uint32_t)std::stoul(next());
            else if (a == "--has-bias") has_bias = (uint32_t)std::stoul(next());
            else if (a == "--has-vlsa") has_vlsa = (uint32_t)std::stoul(next());
            else if (a == "--vlsa-rank") vlsa_rank = (uint32_t)std::stoul(next());
            else if (a == "--scale") scale = std::stof(next());
            else if (a == "--q") q_path = next();
            else if (a == "--kc") kc_path = next();
            else if (a == "--ks") ks_path = next();
            else if (a == "--vc") vc_path = next();
            else if (a == "--vs") vs_path = next();
            else if (a == "--pb") pb_path = next();
            else if (a == "--vl") vl_path = next();
            else if (a == "--vm") vm_path = next();
            else if (a == "--vb") vb_path = next();
            else if (a == "--out") out_path = next();
            else if (a == "--repeats") repeats = std::stoi(next());
            else if (a == "--json") json_out = next();
        }

        MetalCtx ctx;
        if (!ctx.init(metal_path)) return 1;
        if (cmd == "info") return cmd_info(ctx);
        if (cmd == "attn") {
            return cmd_attn(ctx, kv, nq, nkv, T, page_size, splits, has_bias, has_vlsa, vlsa_rank, scale,
                            q_path, kc_path, ks_path, vc_path, vs_path, pb_path, vl_path, vm_path, vb_path, out_path);
        }
        if (cmd == "fp16-attn") {
            return cmd_fp16_attn(ctx, nq, nkv, T, splits, scale, q_path, kc_path, vc_path, out_path);
        }
        if (cmd == "bench") return cmd_bench(ctx, repeats, splits, json_out);

        std::cerr << "Unknown command: " << cmd << "\n";
        return 1;
    }
}
