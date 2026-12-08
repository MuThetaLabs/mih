// TQT-c2 Native Apple Silicon Metal Host Runner (Objective-C++ / Metal.framework)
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
#include <numeric>
#include <string>
#include <vector>

struct DecodeParams {
    uint32_t n_blocks;
    uint32_t do_rot;
};

struct RotParams {
    uint32_t total_blocks;
};

struct GemvParams {
    uint32_t M;
    uint32_t K;
    uint32_t B;
    uint32_t n_blk_k;
};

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
        NSString* src = [NSString stringWithContentsOfFile:nsPath
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src) {
            std::cerr << "ERROR: Failed to read Metal shader file " << metal_path << ": "
                      << (err ? err.localizedDescription.UTF8String : "unknown") << "\n";
            return false;
        }

        // Library 1: Strict IEEE-754 safe math (bit-exact decode parity, zero FMA contraction)
        MTLCompileOptions* optSafe = [[MTLCompileOptions alloc] init];
        optSafe.mathMode = MTLMathModeSafe;
        optSafe.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        lib_safe = [device newLibraryWithSource:src options:optSafe error:&err];
        if (!lib_safe) {
            std::cerr << "ERROR: Metal compile (safe) failed:\n"
                      << (err ? err.localizedDescription.UTF8String : "unknown") << "\n";
            return false;
        }

        // Library 2: Fast math for high-throughput fused GEMV & baselines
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
        NSString* nsName = [NSString stringWithUTF8String:name.c_str()];
        id<MTLFunction> fn = [lib newFunctionWithName:nsName];
        if (!fn) {
            std::cerr << "ERROR: Metal kernel function not found: " << name << "\n";
            return nil;
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            std::cerr << "ERROR: Failed to create pipeline for " << name << ": "
                      << (err ? err.localizedDescription.UTF8String : "unknown") << "\n";
            return nil;
        }
        return pso;
    }
};

static uint64_t xorshift64(uint64_t& state) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

static uint16_t f32_to_f16_simple(float val) {
    // Simple positive/negative finite normal conversion for synthetic benchmark buffers
    __fp16 h = (__fp16)val;
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

static int cmd_info(MetalCtx& ctx) {
    printf("Metal Device: %s\n", ctx.device.name.UTF8String);
    printf("Has Unified Memory: %s\n", ctx.device.hasUnifiedMemory ? "YES" : "NO");
    printf("Recommended Max Working Set: %.2f GiB\n",
           (double)ctx.device.recommendedMaxWorkingSetSize / (1024.0 * 1024.0 * 1024.0));
    printf("Max Threadgroup Memory: %lu B\n", (unsigned long)ctx.device.maxThreadgroupMemoryLength);
    printf("Max Threads Per Threadgroup: %lu\n", (unsigned long)ctx.device.maxThreadsPerThreadgroup.width);
    return 0;
}

static int cmd_decode(MetalCtx& ctx, int kv, int rot, uint32_t n_blocks,
                      const std::string& codes_path, const std::string& scales_path,
                      const std::string& out_path) {
    std::vector<uint8_t> codes_bytes, scales_bytes;
    if (!read_file_bytes(codes_path, codes_bytes) || !read_file_bytes(scales_path, scales_bytes)) {
        std::cerr << "ERROR: Could not read input files.\n";
        return 1;
    }
    const size_t expected_codes = (size_t)n_blocks * (size_t)(8 * kv);
    const size_t expected_scales = (size_t)n_blocks * 2;
    if (codes_bytes.size() != expected_codes || scales_bytes.size() != expected_scales) {
        std::cerr << "ERROR: Size mismatch. codes=" << codes_bytes.size()
                  << " (expected " << expected_codes << "), scales=" << scales_bytes.size()
                  << " (expected " << expected_scales << ")\n";
        return 1;
    }

    std::string kname = "tqt_c2_decode_kv" + std::to_string(kv);
    id<MTLComputePipelineState> pso = ctx.pipeline(kname, /*safe_math=*/true);
    if (!pso) return 1;

    id<MTLBuffer> bufCodes = [ctx.device newBufferWithBytes:codes_bytes.data()
                                                     length:codes_bytes.size()
                                                    options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufScales = [ctx.device newBufferWithBytes:scales_bytes.data()
                                                      length:scales_bytes.size()
                                                     options:MTLResourceStorageModeShared];
    const size_t out_bytes = (size_t)n_blocks * 128 * sizeof(float);
    id<MTLBuffer> bufOut = [ctx.device newBufferWithLength:out_bytes
                                                   options:MTLResourceStorageModeShared];

    DecodeParams params{n_blocks, (uint32_t)(rot ? 1 : 0)};

    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pso];
    [enc setBuffer:bufCodes offset:0 atIndex:0];
    [enc setBuffer:bufScales offset:0 atIndex:1];
    [enc setBuffer:bufOut offset:0 atIndex:2];
    [enc setBytes:&params length:sizeof(params) atIndex:3];

    const NSUInteger tg_threads = 128;  // 4 SIMDgroups = 4 blocks per threadgroup
    const NSUInteger simd_per_tg = tg_threads / 32;
    const NSUInteger n_tg = (n_blocks + simd_per_tg - 1) / simd_per_tg;
    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    if (cb.error) {
        std::cerr << "ERROR: Metal execution failed: " << cb.error.localizedDescription.UTF8String << "\n";
        return 1;
    }
    if (!write_file_bytes(out_path, bufOut.contents, out_bytes)) {
        std::cerr << "ERROR: Failed to write output file.\n";
        return 1;
    }
    return 0;
}

static int cmd_fgemv(MetalCtx& ctx, int kv, uint32_t M, uint32_t K, uint32_t B, bool use_ksplit,
                     const std::string& codes_path, const std::string& scales_path,
                     const std::string& x_path, const std::string& out_path) {
    if (K % 128 != 0 || (B != 1 && B != 4)) {
        std::cerr << "ERROR: K must be multiple of 128 and B must be 1 or 4.\n";
        return 1;
    }
    const uint32_t n_blk_k = K / 128;
    const size_t total_blks = (size_t)M * n_blk_k;
    std::vector<uint8_t> codes_bytes, scales_bytes, x_bytes;
    if (!read_file_bytes(codes_path, codes_bytes) ||
        !read_file_bytes(scales_path, scales_bytes) ||
        !read_file_bytes(x_path, x_bytes)) {
        std::cerr << "ERROR: Could not read input files.\n";
        return 1;
    }
    if (codes_bytes.size() != total_blks * (size_t)(8 * kv) ||
        scales_bytes.size() != total_blks * 2 ||
        x_bytes.size() != (size_t)B * K * sizeof(float)) {
        std::cerr << "ERROR: Input buffer size mismatch.\n";
        return 1;
    }

    id<MTLComputePipelineState> psoRot = ctx.pipeline("tqt_rot_x_f32", /*safe_math=*/true);
    std::string gname;
    if (B == 1) {
        gname = (use_ksplit ? "tqt_c2_fgemv_b1_ksplit_kv" : "tqt_c2_fgemv_b1_kv") + std::to_string(kv);
    } else {
        gname = "tqt_c2_fgemv_b4_kv" + std::to_string(kv);
    }
    id<MTLComputePipelineState> psoGemv = ctx.pipeline(gname, /*safe_math=*/false);
    if (!psoRot || !psoGemv) return 1;

    id<MTLBuffer> bufCodes = [ctx.device newBufferWithBytes:codes_bytes.data()
                                                     length:codes_bytes.size()
                                                    options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufScales = [ctx.device newBufferWithBytes:scales_bytes.data()
                                                      length:scales_bytes.size()
                                                     options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufX = [ctx.device newBufferWithBytes:x_bytes.data()
                                                 length:x_bytes.size()
                                                options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufXrot = [ctx.device newBufferWithLength:x_bytes.size()
                                                    options:MTLResourceStorageModeShared];
    const size_t y_bytes = (size_t)B * M * sizeof(float);
    id<MTLBuffer> bufY = [ctx.device newBufferWithLength:y_bytes
                                                 options:MTLResourceStorageModeShared];

    RotParams rparams{B * n_blk_k};
    GemvParams gparams{M, K, B, n_blk_k};

    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:psoRot];
        [enc setBuffer:bufX offset:0 atIndex:0];
        [enc setBuffer:bufXrot offset:0 atIndex:1];
        [enc setBytes:&rparams length:sizeof(rparams) atIndex:2];
        const NSUInteger tg = 128;
        const NSUInteger n_tg = (rparams.total_blocks + 3) / 4;
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
    }
    {
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:psoGemv];
        [enc setBuffer:bufCodes offset:0 atIndex:0];
        [enc setBuffer:bufScales offset:0 atIndex:1];
        [enc setBuffer:bufXrot offset:0 atIndex:2];
        [enc setBuffer:bufY offset:0 atIndex:3];
        [enc setBytes:&gparams length:sizeof(gparams) atIndex:4];
        const NSUInteger tg = (B == 4) ? 256 : 128;
        const NSUInteger rows_per_tg = (B == 4) ? 8 : ((B == 1 && use_ksplit) ? 2 : 4);
        const NSUInteger n_tg = (M + rows_per_tg - 1) / rows_per_tg;
        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];

    if (cb.error) {
        std::cerr << "ERROR: Metal execution failed: " << cb.error.localizedDescription.UTF8String << "\n";
        return 1;
    }
    if (!write_file_bytes(out_path, bufY.contents, y_bytes)) {
        std::cerr << "ERROR: Failed to write output.\n";
        return 1;
    }
    return 0;
}

struct BenchResult {
    std::string name;
    int kv;
    int B;
    double bpw;
    size_t role_bytes;
    double us_per_role;
    double gweight_s;
    double eff_gb_s;
    double pct_120gbs;
    double proj_40L_8E_ms;  // 40 layers * 8 experts * 3 roles = 960 roles
};

static double median_double(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static int cmd_bench(MetalCtx& ctx, uint32_t M, uint32_t K, size_t pool_mb, int repeats,
                     const std::string& json_out) {
    const uint32_t n_blk_k = K / 128;
    const size_t weights_per_role = (size_t)M * K;
    const size_t blks_per_role = (size_t)M * n_blk_k;
    constexpr double kM4PeakGBs = 120.0;
    constexpr double kMoERoles = 40.0 * 8.0 * 3.0;  // 40 layers * 8 active experts * 3 projections (gate/up/down)

    printf("=== Apple Silicon M4 Metal TQT-c2 Benchmark ===\n");
    printf("Device: %s | Unified Memory: %s | Geometry: %u x %u (%zu weights/role)\n",
           ctx.device.name.UTF8String, ctx.device.hasUnifiedMemory ? "YES" : "NO",
           M, K, weights_per_role);
    printf("Cold-DRAM streaming pool target: >= %zu MiB (bypasses M4 8 MiB SLC)\n", pool_mb);
    printf("Repeats per measurement: %d (median GPU hardware timestamp GPUStartTime..GPUEndTime)\n\n", repeats);

    // Prepare x and x_rot buffers for B = 4 (first 1*K used for B = 1)
    id<MTLBuffer> bufX = [ctx.device newBufferWithLength:(size_t)4 * K * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufXrot = [ctx.device newBufferWithLength:(size_t)4 * K * sizeof(float)
                                                    options:MTLResourceStorageModeShared];
    id<MTLBuffer> bufY = [ctx.device newBufferWithLength:(size_t)4 * M * sizeof(float)
                                                 options:MTLResourceStorageModeShared];
    uint64_t rng = 0x123456789ABCDEF0ULL;
    float* xptr = (float*)bufX.contents;
    for (size_t i = 0; i < (size_t)4 * K; ++i) {
        xptr[i] = ((float)(int64_t)(xorshift64(rng) & 0xFFFF) - 32768.0f) * 1e-4f;
    }

    id<MTLComputePipelineState> psoRot = ctx.pipeline("tqt_rot_x_f32", true);
    if (!psoRot) return 1;

    // Measure isolated rotation latency for B=1 and B=4
    auto bench_rot = [&](uint32_t B) -> double {
        RotParams rp{B * n_blk_k};
        const int batch_dispatches = 256;
        const NSUInteger n_tg = (rp.total_blocks + 3) / 4;
        // Warmup
        {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoRot];
            [enc setBuffer:bufX offset:0 atIndex:0];
            [enc setBuffer:bufXrot offset:0 atIndex:1];
            [enc setBytes:&rp length:sizeof(rp) atIndex:2];
            for (int i = 0; i < 32; ++i)
                [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        std::vector<double> samples;
        for (int r = 0; r < repeats; ++r) {
            id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:psoRot];
            [enc setBuffer:bufX offset:0 atIndex:0];
            [enc setBuffer:bufXrot offset:0 atIndex:1];
            [enc setBytes:&rp length:sizeof(rp) atIndex:2];
            for (int i = 0; i < batch_dispatches; ++i)
                [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double dt_us = (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / batch_dispatches;
            samples.push_back(dt_us);
        }
        return median_double(samples);
    };

    double rot_b1_us = bench_rot(1);
    double rot_b4_us = bench_rot(4);
    printf("Activation Hadamard rotation tqt_rot_x_f32 (K=%u): B=1 -> %.3f us | B=4 -> %.3f us\n\n",
           K, rot_b1_us, rot_b4_us);

    std::vector<BenchResult> cold_results;
    std::vector<BenchResult> warm_results;

    // 1. Benchmark all 4 TQT-c2 bitrates (KV = 4, 5, 6, 8)
    const int kvs[4] = {4, 5, 6, 8};
    for (int kv : kvs) {
        const double bpw = (double)(8 * kv * 8 + 16) / 128.0;
        const size_t codes_role_bytes = blks_per_role * (size_t)(8 * kv);
        const size_t scales_role_bytes = blks_per_role * 2;
        const size_t role_bytes = codes_role_bytes + scales_role_bytes;

        // Allocate cold pool >= pool_mb MiB
        size_t n_pool = std::max<size_t>(16, (pool_mb * 1024ULL * 1024ULL + role_bytes - 1) / role_bytes);
        // Cap dispatches per CB to keep GPU responsive while streaming > pool_mb
        const size_t codes_pool_bytes = n_pool * codes_role_bytes;
        const size_t scales_pool_bytes = n_pool * scales_role_bytes;

        id<MTLBuffer> bufCodes = [ctx.device newBufferWithLength:codes_pool_bytes
                                                         options:MTLResourceStorageModeShared];
        id<MTLBuffer> bufScales = [ctx.device newBufferWithLength:scales_pool_bytes
                                                          options:MTLResourceStorageModeShared];
        if (!bufCodes || !bufScales) {
            std::cerr << "ERROR: Failed to allocate pool for KV=" << kv << "\n";
            return 1;
        }
        // Populate with deterministic pseudo-random codewords and finite scales <= 0x7BFF
        uint32_t* cptr = (uint32_t*)bufCodes.contents;
        size_t n_u32 = codes_pool_bytes / 4;
        for (size_t i = 0; i < n_u32; ++i) {
            cptr[i] = (uint32_t)xorshift64(rng);
        }
        uint16_t* sptr = (uint16_t*)bufScales.contents;
        size_t n_s = scales_pool_bytes / 2;
        uint16_t sc_val = f32_to_f16_simple(0.03125f);
        for (size_t i = 0; i < n_s; ++i) sptr[i] = sc_val;

        // (a) Standalone Decode benchmark (writes FP32 output buffer, 1 role buffer reused to test decode throughput)
        {
            id<MTLComputePipelineState> psoDec = ctx.pipeline("tqt_c2_decode_kv" + std::to_string(kv), true);
            id<MTLBuffer> bufDecOut = [ctx.device newBufferWithLength:weights_per_role * sizeof(float)
                                                              options:MTLResourceStorageModeShared];
            DecodeParams dp{(uint32_t)blks_per_role, 1u};
            const NSUInteger n_tg = (blks_per_role + 3) / 4;

            auto run_dec = [&](size_t stride_slots) -> double {
                // Warmup
                {
                    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:psoDec];
                    [enc setBuffer:bufDecOut offset:0 atIndex:2];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:3];
                    for (size_t i = 0; i < 8; ++i) {
                        size_t slot = stride_slots ? (i % n_pool) : 0;
                        [enc setBuffer:bufCodes offset:slot * codes_role_bytes atIndex:0];
                        [enc setBuffer:bufScales offset:slot * scales_role_bytes atIndex:1];
                        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
                const size_t n_disp = stride_slots ? n_pool : 128;
                std::vector<double> samples;
                for (int r = 0; r < repeats; ++r) {
                    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:psoDec];
                    [enc setBuffer:bufDecOut offset:0 atIndex:2];
                    [enc setBytes:&dp length:sizeof(dp) atIndex:3];
                    for (size_t i = 0; i < n_disp; ++i) {
                        size_t slot = stride_slots ? (i % n_pool) : 0;
                        [enc setBuffer:bufCodes offset:slot * codes_role_bytes atIndex:0];
                        [enc setBuffer:bufScales offset:slot * scales_role_bytes atIndex:1];
                        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    samples.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / (double)n_disp);
                }
                return median_double(samples);
            };
            double us = run_dec(1);
            // Decode reads role_bytes and writes weights_per_role * 4 bytes (FP32)
            double rw_bytes = (double)role_bytes + (double)(weights_per_role * sizeof(float));
            double gws = (double)weights_per_role / (us * 1e3);
            double gbs = rw_bytes / (us * 1e3);
            cold_results.push_back({
                "TQT-c2 Decode (FP32 out) KV=" + std::to_string(kv),
                kv, 1, bpw, role_bytes, us, gws, gbs, 100.0 * gbs / kM4PeakGBs,
                (us * kMoERoles) / 1000.0
            });
        }

        // (b) Hadamard-Dual Fused GEMV benchmarks: B=1 (std), B=1 (ksplit), B=4 (std)
        struct Variant {
            std::string label;
            std::string kernel;
            uint32_t B;
            NSUInteger tg_threads;
            NSUInteger rows_per_tg;
        };
        std::vector<Variant> variants = {
            {"TQT-c2 Fused GEMV B=1 (std) KV=" + std::to_string(kv),
             "tqt_c2_fgemv_b1_kv" + std::to_string(kv), 1, 128, 4},
            {"TQT-c2 Fused GEMV B=1 (ksplit) KV=" + std::to_string(kv),
             "tqt_c2_fgemv_b1_ksplit_kv" + std::to_string(kv), 1, 128, 2},
            {"TQT-c2 Fused GEMV B=4 (tgx) KV=" + std::to_string(kv),
             "tqt_c2_fgemv_b4_kv" + std::to_string(kv), 4, 256, 8},
        };

        for (const auto& var : variants) {
            id<MTLComputePipelineState> pso = ctx.pipeline(var.kernel, false);
            if (!pso) return 1;
            GemvParams gp{M, K, var.B, n_blk_k};
            RotParams rp{var.B * n_blk_k};
            const NSUInteger n_tg = (M + var.rows_per_tg - 1) / var.rows_per_tg;
            const NSUInteger n_tg_rot = (rp.total_blocks + 3) / 4;

            auto run_fgemv = [&](bool cold, bool concurrent) -> double {
                const size_t n_disp = cold ? n_pool : 256;
                auto make_enc = [&](id<MTLCommandBuffer> cb) -> id<MTLComputeCommandEncoder> {
                    if (concurrent) return [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    return [cb computeCommandEncoder];
                };
                // Warmup
                {
                    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:psoRot];
                    [enc setBuffer:bufX offset:0 atIndex:0];
                    [enc setBuffer:bufXrot offset:0 atIndex:1];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(n_tg_rot, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc endEncoding];
                    id<MTLComputeCommandEncoder> enc2 = make_enc(cb);
                    [enc2 setComputePipelineState:pso];
                    [enc2 setBuffer:bufXrot offset:0 atIndex:2];
                    [enc2 setBuffer:bufY offset:0 atIndex:3];
                    [enc2 setBytes:&gp length:sizeof(gp) atIndex:4];
                    for (size_t i = 0; i < 16; ++i) {
                        size_t slot = cold ? (i % n_pool) : 0;
                        [enc2 setBuffer:bufCodes offset:slot * codes_role_bytes atIndex:0];
                        [enc2 setBuffer:bufScales offset:slot * scales_role_bytes atIndex:1];
                        [enc2 dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(var.tg_threads, 1, 1)];
                    }
                    [enc2 endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
                std::vector<double> samples;
                for (int r = 0; r < repeats; ++r) {
                    id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                    {
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                        [enc setComputePipelineState:psoRot];
                        [enc setBuffer:bufX offset:0 atIndex:0];
                        [enc setBuffer:bufXrot offset:0 atIndex:1];
                        [enc setBytes:&rp length:sizeof(rp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(n_tg_rot, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc endEncoding];
                    }
                    {
                        id<MTLComputeCommandEncoder> enc2 = make_enc(cb);
                        [enc2 setComputePipelineState:pso];
                        [enc2 setBuffer:bufXrot offset:0 atIndex:2];
                        [enc2 setBuffer:bufY offset:0 atIndex:3];
                        [enc2 setBytes:&gp length:sizeof(gp) atIndex:4];
                        for (size_t i = 0; i < n_disp; ++i) {
                            size_t slot = cold ? (i % n_pool) : 0;
                            [enc2 setBuffer:bufCodes offset:slot * codes_role_bytes atIndex:0];
                            [enc2 setBuffer:bufScales offset:slot * scales_role_bytes atIndex:1];
                            [enc2 dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(var.tg_threads, 1, 1)];
                        }
                        [enc2 endEncoding];
                    }
                    [cb commit];
                    [cb waitUntilCompleted];
                    samples.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / (double)n_disp);
                }
                return median_double(samples);
            };

            double us_cold = run_fgemv(true, false);
            double bytes_cold = (double)role_bytes + (double)(var.B * K * sizeof(float)) + (double)(var.B * M * sizeof(float));
            double gws_cold = (double)(weights_per_role * var.B) / (us_cold * 1e3);
            double gbs_cold = bytes_cold / (us_cold * 1e3);
            double rot_overhead_ms = (var.B == 1 ? rot_b1_us : rot_b4_us) * (40.0 * 9.0) / 1000.0;
            double proj_ms = (us_cold * kMoERoles) / 1000.0 + rot_overhead_ms;

            cold_results.push_back({
                var.label, kv, (int)var.B, bpw, role_bytes, us_cold, gws_cold, gbs_cold,
                100.0 * gbs_cold / kM4PeakGBs, proj_ms
            });

            if (var.kernel.find("ksplit") == std::string::npos) {
                double us_conc = run_fgemv(true, true);
                double gws_conc = (double)(weights_per_role * var.B) / (us_conc * 1e3);
                double gbs_conc = bytes_cold / (us_conc * 1e3);
                double proj_conc_ms = (us_conc * kMoERoles) / 1000.0 + rot_overhead_ms;
                cold_results.push_back({
                    var.label + " [conc]", kv, (int)var.B, bpw, role_bytes, us_conc, gws_conc, gbs_conc,
                    100.0 * gbs_conc / kM4PeakGBs, proj_conc_ms
                });

                double us_warm = run_fgemv(false, false);
                double gws_warm = (double)(weights_per_role * var.B) / (us_warm * 1e3);
                double gbs_warm = bytes_cold / (us_warm * 1e3);
                warm_results.push_back({
                    var.label + " [L2/SLC-warm]", kv, (int)var.B, bpw, role_bytes, us_warm,
                    gws_warm, gbs_warm, 100.0 * gbs_warm / kM4PeakGBs, (us_warm * kMoERoles) / 1000.0
                });
            }
        }
    }

    // 2. Benchmark Materialized FP16 & FP32 GEMV Baselines (Cold DRAM streaming >= pool_mb MiB)
    struct BaseSpec {
        std::string label;
        std::string kernel;
        uint32_t B;
        size_t elem_bytes;
        double bpw;
    };
    std::vector<BaseSpec> bases = {
        {"Baseline FP16 GEMV B=1", "baseline_gemv_fp16_b1", 1, 2, 16.0},
        {"Baseline FP16 GEMV B=4", "baseline_gemv_fp16_b4", 4, 2, 16.0},
        {"Baseline FP32 GEMV B=1", "baseline_gemv_fp32_b1", 1, 4, 32.0},
        {"Baseline FP32 GEMV B=4", "baseline_gemv_fp32_b4", 4, 4, 32.0},
    };
    for (const auto& bs : bases) {
        const size_t role_bytes = weights_per_role * bs.elem_bytes;
        size_t n_pool = std::max<size_t>(16, (pool_mb * 1024ULL * 1024ULL + role_bytes - 1) / role_bytes);
        id<MTLBuffer> bufW = [ctx.device newBufferWithLength:n_pool * role_bytes
                                                     options:MTLResourceStorageModeShared];
        if (!bufW) {
            std::cerr << "ERROR: Failed to allocate baseline pool.\n";
            return 1;
        }
        // Touch pages so unified memory is resident
        std::memset(bufW.contents, 0x3C, n_pool * role_bytes);

        id<MTLComputePipelineState> pso = ctx.pipeline(bs.kernel, false);
        GemvParams gp{M, K, bs.B, n_blk_k};
        const NSUInteger n_tg = (M + 3) / 4;

        auto run_base = [&](bool concurrent) -> double {
            auto make_enc = [&](id<MTLCommandBuffer> cb) -> id<MTLComputeCommandEncoder> {
                if (concurrent) return [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                return [cb computeCommandEncoder];
            };
            // Warmup
            {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = make_enc(cb);
                [enc setComputePipelineState:pso];
                [enc setBuffer:bufX offset:0 atIndex:1];
                [enc setBuffer:bufY offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                for (size_t i = 0; i < 8; ++i) {
                    [enc setBuffer:bufW offset:(i % n_pool) * role_bytes atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
            std::vector<double> samples;
            for (int r = 0; r < repeats; ++r) {
                id<MTLCommandBuffer> cb = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = make_enc(cb);
                [enc setComputePipelineState:pso];
                [enc setBuffer:bufX offset:0 atIndex:1];
                [enc setBuffer:bufY offset:0 atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                for (size_t i = 0; i < n_pool; ++i) {
                    [enc setBuffer:bufW offset:i * role_bytes atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                samples.push_back((cb.GPUEndTime - cb.GPUStartTime) * 1e6 / (double)n_pool);
            }
            return median_double(samples);
        };

        double total_bytes = (double)role_bytes + (double)(bs.B * K * sizeof(float)) + (double)(bs.B * M * sizeof(float));
        for (bool conc : {false, true}) {
            double us = run_base(conc);
            double gws = (double)(weights_per_role * bs.B) / (us * 1e3);
            double gbs = total_bytes / (us * 1e3);
            cold_results.push_back({
                conc ? (bs.label + " [conc]") : bs.label, 0, (int)bs.B, bs.bpw, role_bytes, us, gws, gbs,
                100.0 * gbs / kM4PeakGBs, (us * kMoERoles) / 1000.0
            });
        }
    }

    // Print formatted results table
    printf("%-38s | %5s | %8s | %8s | %9s | %8s | %6s | %9s\n",
           "Kernel (Cold DRAM Pool)", "bpw", "Role KiB", "us/role", "Gweight/s", "Eff GB/s", "%120GB", "40Lx8E ms");
    printf("---------------------------------------+-------+----------+----------+-----------+----------+--------+----------\n");
    for (const auto& r : cold_results) {
        printf("%-38s | %5.3f | %8.1f | %8.2f | %9.2f | %8.2f | %5.1f%% | %9.2f\n",
               r.name.c_str(), r.bpw, (double)r.role_bytes / 1024.0, r.us_per_role,
               r.gweight_s, r.eff_gb_s, r.pct_120gbs, r.proj_40L_8E_ms);
    }

    printf("\n--- Reference: Single-Matrix L2/SLC-Warm Timings (NOT DRAM-limited) ---\n");
    for (const auto& r : warm_results) {
        printf("%-52s | %8.2f us/role | %9.2f Gweight/s\n",
               r.name.c_str(), r.us_per_role, r.gweight_s);
    }

    if (!json_out.empty()) {
        std::ofstream jf(json_out, std::ios::trunc);
        jf << "{\n";
        jf << "  \"device\": \"" << ctx.device.name.UTF8String << "\",\n";
        jf << "  \"M\": " << M << ", \"K\": " << K << ", \"pool_mb\": " << pool_mb << ",\n";
        jf << "  \"rot_b1_us\": " << rot_b1_us << ", \"rot_b4_us\": " << rot_b4_us << ",\n";
        jf << "  \"cold\": [\n";
        for (size_t i = 0; i < cold_results.size(); ++i) {
            const auto& r = cold_results[i];
            jf << "    {\"name\": \"" << r.name << "\", \"kv\": " << r.kv << ", \"B\": " << r.B
               << ", \"bpw\": " << r.bpw << ", \"role_bytes\": " << r.role_bytes
               << ", \"us_per_role\": " << r.us_per_role << ", \"gweight_s\": " << r.gweight_s
               << ", \"eff_gb_s\": " << r.eff_gb_s << ", \"pct_120gbs\": " << r.pct_120gbs
               << ", \"proj_40L_8E_ms\": " << r.proj_40L_8E_ms << "}"
               << (i + 1 < cold_results.size() ? "," : "") << "\n";
        }
        jf << "  ],\n  \"warm\": [\n";
        for (size_t i = 0; i < warm_results.size(); ++i) {
            const auto& r = warm_results[i];
            jf << "    {\"name\": \"" << r.name << "\", \"kv\": " << r.kv << ", \"B\": " << r.B
               << ", \"us_per_role\": " << r.us_per_role << ", \"gweight_s\": " << r.gweight_s << "}"
               << (i + 1 < warm_results.size() ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
    }
    return 0;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 2) {
            std::cerr << "Usage: tqt_metal_runner <info|decode|fgemv|bench> [options]\n";
            return 1;
        }
        std::string cmd = argv[1];
        std::string metal_path = "metal/tqt_metal.metal";
        int kv = 4, rot = 1, repeats = 15;
        uint32_t n_blocks = 0, M = 512, K = 2048, B = 1;
        size_t pool_mb = 128;
        bool use_ksplit = false;
        std::string codes_path, scales_path, x_path, out_path, json_out;

        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) { std::cerr << "Missing arg after " << a << "\n"; std::exit(1); }
                return argv[++i];
            };
            if (a == "--metal") metal_path = next();
            else if (a == "--kv") kv = std::stoi(next());
            else if (a == "--rot") rot = std::stoi(next());
            else if (a == "--nblocks") n_blocks = (uint32_t)std::stoul(next());
            else if (a == "--M") M = (uint32_t)std::stoul(next());
            else if (a == "--K") K = (uint32_t)std::stoul(next());
            else if (a == "--B") B = (uint32_t)std::stoul(next());
            else if (a == "--ksplit") use_ksplit = (std::stoi(next()) != 0);
            else if (a == "--codes") codes_path = next();
            else if (a == "--scales") scales_path = next();
            else if (a == "--x") x_path = next();
            else if (a == "--out") out_path = next();
            else if (a == "--pool-mb") pool_mb = std::stoull(next());
            else if (a == "--repeats") repeats = std::stoi(next());
            else if (a == "--json") json_out = next();
        }

        MetalCtx ctx;
        if (!ctx.init(metal_path)) return 1;

        if (cmd == "info") return cmd_info(ctx);
        if (cmd == "decode") return cmd_decode(ctx, kv, rot, n_blocks, codes_path, scales_path, out_path);
        if (cmd == "fgemv") return cmd_fgemv(ctx, kv, M, K, B, use_ksplit, codes_path, scales_path, x_path, out_path);
        if (cmd == "bench") return cmd_bench(ctx, M, K, pool_mb, repeats, json_out);

        std::cerr << "Unknown command: " << cmd << "\n";
        return 1;
    }
}
