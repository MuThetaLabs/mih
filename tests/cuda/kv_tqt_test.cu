// SPDX-License-Identifier: Apache-2.0
// tests/cuda/kv_tqt_test.cu - standalone device test of csrc/kv_tqt_seal_r2.cu (TQT-KV with 64-token FP16 open-block
// staging, per-block mean centering, the FP16 sink page 0, rollback and rewind hydration).  Needs a CUDA device; exits
// 77 (skip) without one.  Every check reads the cache back through the kernel's own gather path (kv_gather_tqt_step),
// so no attention kernel is needed:
//   T1/T2  zero-LUT decode bit-exact vs a host reference, adversarial scales (TQT-CLAMP-1)      (KV = 4, 5)
//   T3     R128 forward / inverse round trip
//   T4     direct (unstaged) encode SQNR
//   T6     prefill 50 + decode 50..79: sink and open block exact FP16, sealed_end 64
//   T7     a poisoned 4-token draft window [62, 66) rolled back: cells < 64 exact (sink), sealed_end 64
//   T8     prefill [0, 50) + [50, 250): sealed blocks 1..2 mean-centered SQNR, tail exact, sealed_end 192
//   T9     rewind to 94 inside sealed block 1: rows [64, 94) hydrated (SQNR)
//   T10    a rejected draft seals the open block; a batched re-read at 120 keeps rows [64, 120) exact
//   T11    a verify window rewinds two blocks: rows [64, 70) hydrated from codes + mu, not another block's rows
//   T12    a rewind into block 0 after its stage half moved on: rows [0, 30) copied from the sink, bit for bit
// Not run on the release host (CPU only).  The engine-integrated version of T1-T12 passed on an RTX 4090 Laptop at
// 80.00 W (README.md, "Verified receipts").
#include "kv_tqt.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace tqt;

namespace {
int g_pass = 0, g_fail = 0;
void check(bool ok, const char* msg) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", msg);
    (ok ? g_pass : g_fail)++;
}
uint16_t f2h(float x) { return __half_as_ushort(__float2half_rn(x)); }
float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// host reference of the zero-LUT decode (c2 window hash, TQT-CLAMP-1)
void host_decode_head(int kv, const uint8_t* head, float out[256]) {
    const int L = 10 + kv, nbits = 64 * kv;
    const uint32_t hmul = 0x9E3779B1u << (32 - L), hadd = 0x7F4A7C15u << (32 - L);
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(head + 16 * kv);
    for (int blk = 0; blk < 2; ++blk) {
        const uint8_t* cb = head + blk * 8 * kv;
        uint16_t sh = scales[blk];
        if ((sh & 0x7FFFu) > 0x7BFFu) sh = 0x7BFFu;
        const float sc = h2f(sh);
        for (int p = 0; p < 64; ++p) {
            uint32_t win = 0;
            for (int b = 0; b < L; ++b) {
                const int bit = (p * kv + b) % nbits;
                win |= ((uint32_t) ((cb[bit >> 3] >> (bit & 7)) & 1u)) << b;
            }
            const uint32_t x = win * hmul + hadd, y = (x << 16) | (x >> 16);
            const uint32_t z = y * 0x2C1B3C6Du + 0x9E3779B9u, u = z * 0x297A2D39u + 0x7F4A7C15u;
            const uint32_t h1 = (z & 0x8FFF8FFFu) ^ 0x3B603B60u, h2 = (u & 0x8FFF8FFFu) ^ 0x3B603B60u;
            out[blk * 128 + 2 * p] = h2f(f2h(h2f((uint16_t) (h1 & 0xFFFFu)) + h2f((uint16_t) (h2 & 0xFFFFu)))) * sc;
            out[blk * 128 + 2 * p + 1] = h2f(f2h(h2f((uint16_t) (h1 >> 16)) + h2f((uint16_t) (h2 >> 16)))) * sc;
        }
    }
}
uint32_t rng(uint32_t& s) { return s = s * 1664525u + 1013904223u; }
float gauss(uint32_t& s) { float a = 0.0f; for (int i = 0; i < 12; ++i) a += (float) (rng(s) >> 8) * (1.0f / 16777216.0f); return a - 6.0f; }

struct Dev {
    int kv;
    TqtKvShapes s{};
    size_t pool_b = 0, mu_b = 0, stg_b = 0;
    uint8_t *k = nullptr, *v = nullptr;
    uint16_t *kmu = nullptr, *vmu = nullptr, *sk = nullptr, *sv = nullptr, *ks = nullptr, *vs = nullptr;
    int32_t *ctl = nullptr, *pt = nullptr, *win = nullptr, *ids = nullptr, *gstep = nullptr;
    float *K = nullptr, *V = nullptr, *poison = nullptr;
    std::vector<float> hK;   // rotated K, [T][2][256]
    Dev(int kv_, int T) : kv(kv_) {
        s.n_head = 16; s.n_head_kv = 2; s.head_dim = 256; s.page_size = 64;
        const int n_pages = 4, bph = (int) kv_tqt_bytes_per_head(kv, 256);
        pool_b = (size_t) n_pages * 2 * 64 * bph; mu_b = (size_t) n_pages * 2 * 256 * 2; stg_b = (size_t) kTqtStageTotalRows * 2 * 256 * 2;
        cudaMalloc(&k, pool_b); cudaMalloc(&v, pool_b); cudaMalloc(&kmu, mu_b); cudaMalloc(&vmu, mu_b);
        cudaMalloc(&sk, stg_b); cudaMalloc(&sv, stg_b); cudaMalloc(&ctl, kTqtCtlInts * sizeof(int32_t));
        cudaMalloc(&pt, n_pages * sizeof(int32_t)); cudaMalloc(&win, 16 * kStepCount * sizeof(int32_t));
        cudaMalloc(&ids, 256 * sizeof(int32_t)); cudaMalloc(&gstep, kStepCount * sizeof(int32_t));
        cudaMalloc(&ks, (size_t) 256 * 2 * 256 * 2); cudaMalloc(&vs, (size_t) 256 * 2 * 256 * 2);
        const int32_t hpt[4] = {3, 1, 0, 2};
        cudaMemcpy(pt, hpt, sizeof hpt, cudaMemcpyHostToDevice);
        uint32_t seed = 99901u + (uint32_t) kv * 1337u;
        std::vector<float> bias(512), hk((size_t) T * 512), hv((size_t) T * 512), hp((size_t) 16 * 512, -6.25f);
        for (auto& b : bias) b = 3.0f * gauss(seed);   // a strong per-channel DC bias, as real K/V have
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < 512; ++i) { hk[(size_t) t * 512 + i] = bias[i] + gauss(seed); hv[(size_t) t * 512 + i] = 0.5f * bias[i] + gauss(seed); }
        cudaMalloc(&K, hk.size() * 4); cudaMalloc(&V, hv.size() * 4); cudaMalloc(&poison, hp.size() * 4);
        cudaMemcpy(K, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(V, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(poison, hp.data(), hp.size() * 4, cudaMemcpyHostToDevice);
        tqt_rot128_fwd_pair_cuda(K, V, (int64_t) T * 2, nullptr);
        cudaDeviceSynchronize();
        hK.resize(hk.size());
        cudaMemcpy(hK.data(), K, hk.size() * 4, cudaMemcpyDeviceToHost);
    }
    void reset() {
        cudaMemset(k, 0, pool_b); cudaMemset(v, 0, pool_b); cudaMemset(kmu, 0, mu_b); cudaMemset(vmu, 0, mu_b);
        cudaMemset(sk, 0, stg_b); cudaMemset(sv, 0, stg_b);
        int32_t c[kTqtCtlInts]; tqt_ctl_fresh(c);
        cudaMemcpy(ctl, c, sizeof c, cudaMemcpyHostToDevice);
    }
    const float* Kat(int p) const { return K + (size_t) p * 512; }
    const float* Vat(int p) const { return V + (size_t) p * 512; }
    void batch(int p0, int n) { kv_append_tqt_batch(kv, k, v, kmu, vmu, sk, sv, ctl, pt, p0, n, Kat(p0), Vat(p0), s, nullptr); }
    void window(int p0, int n, const float* kc, const float* vc) {
        std::vector<int32_t> hs((size_t) n * kStepCount, 0);
        for (int i = 0; i < n; ++i) hs[(size_t) i * kStepCount + kStepPos] = p0 + i;
        cudaMemcpy(win, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
        kv_append_tqt_steps(kv, k, v, kmu, vmu, sk, sv, ctl, pt, win, kStepCount, n, kc, vc, s, nullptr);
    }
    int32_t sealed_end() { int32_t c[kTqtCtlInts]; cudaDeviceSynchronize(); cudaMemcpy(c, ctl, sizeof c, cudaMemcpyDeviceToHost); return c[0]; }
    // K of cells [c0, c1) as the attention path would read them (FP16), [cell][2][256]
    std::vector<uint16_t> gather(int c0, int c1) {
        const int n = c1 - c0;
        std::vector<int32_t> h(n), st(kStepCount, 0);
        for (int i = 0; i < n; ++i) h[i] = c0 + i;
        st[kStepWidth] = n;
        cudaMemcpy(ids, h.data(), n * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(gstep, st.data(), st.size() * 4, cudaMemcpyHostToDevice);
        kv_gather_tqt_step(kv, k, v, kmu, vmu, sk, sv, ctl, pt, ids, gstep, n, s, ks, vs, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint16_t> out((size_t) n * 512);
        cudaMemcpy(out.data(), ks, out.size() * 2, cudaMemcpyDeviceToHost);
        return out;
    }
    bool exact(int c0, int c1) {
        const auto g = gather(c0, c1);
        for (int t = c0; t < c1; ++t)
            for (int i = 0; i < 512; ++i)
                if (g[(size_t) (t - c0) * 512 + i] != f2h(hK[(size_t) t * 512 + i])) return false;
        return true;
    }
    double sqnr(int c0, int c1) {
        const auto g = gather(c0, c1);
        double sig = 0, err = 0;
        for (int t = c0; t < c1; ++t)
            for (int i = 0; i < 512; ++i) {
                const double o = hK[(size_t) t * 512 + i], x = h2f(g[(size_t) (t - c0) * 512 + i]);
                sig += o * o; err += (o - x) * (o - x);
            }
        return 10.0 * std::log10(sig / std::max(err, 1e-30));
    }
    // stage rows [p0, p0 + n) (row p & 127) equal FP16(K), bit for bit
    bool stage_exact(int p0, int n) {
        std::vector<uint16_t> h((size_t) n * 512);
        cudaDeviceSynchronize();
        cudaMemcpy(h.data(), sk + (size_t) (p0 & (kTqtStageRows - 1)) * 512, h.size() * 2, cudaMemcpyDeviceToHost);
        for (int t = 0; t < n; ++t)
            for (int i = 0; i < 512; ++i)
                if (h[(size_t) t * 512 + i] != f2h(hK[(size_t) (p0 + t) * 512 + i])) return false;
        return true;
    }
};
}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("SKIPPED: no CUDA device\n");
        return 77;
    }
    tqt_init_encoder_tables();
    char buf[200];
    for (int kv : {4, 5}) {
        // T1/T2: decode parity with adversarial scales
        {
            const int bph = (int) kv_tqt_bytes_per_head(kv, 256), rows = 16;
            std::vector<uint8_t> hp((size_t) rows * bph);
            uint32_t seed = 12345u + (uint32_t) kv * 999u;
            for (auto& b : hp) b = (uint8_t) (rng(seed) >> 24);
            const uint16_t adv[8] = {0x3C00u, 0x3800u, 0x7BFFu, 0x7C00u, 0xFC00u, 0x7E00u, 0xFFFFu, 0x0000u};
            for (int r = 0; r < rows; ++r) {
                uint16_t* sc = reinterpret_cast<uint16_t*>(hp.data() + r * bph + 16 * kv);
                sc[0] = adv[r % 8]; sc[1] = adv[(r + 3) % 8];
            }
            uint8_t* dp = nullptr; float* dout = nullptr;
            cudaMalloc(&dp, hp.size()); cudaMalloc(&dout, (size_t) rows * 256 * 4);
            cudaMemcpy(dp, hp.data(), hp.size(), cudaMemcpyHostToDevice);
            tqt_decode_rows_cuda(kv, dp, dout, rows, nullptr);
            std::vector<float> g((size_t) rows * 256);
            cudaDeviceSynchronize();
            cudaMemcpy(g.data(), dout, g.size() * 4, cudaMemcpyDeviceToHost);
            int bad = 0, nonfinite = 0;
            for (int r = 0; r < rows; ++r) {
                float ref[256];
                host_decode_head(kv, hp.data() + r * bph, ref);
                for (int d = 0; d < 256; ++d) {
                    nonfinite += !std::isfinite(g[(size_t) r * 256 + d]);
                    bad += std::memcmp(&g[(size_t) r * 256 + d], &ref[d], 4) != 0;
                }
            }
            cudaFree(dp); cudaFree(dout);
            std::snprintf(buf, sizeof buf, "T1/T2 KV=%d zero-LUT decode bit-exact, TQT-CLAMP-1 (mismatches=%d nonfinite=%d)", kv, bad, nonfinite);
            check(bad == 0 && nonfinite == 0, buf);
        }
        Dev d(kv, 250);
        if (kv == 4) {   // T3: R128 round trip
            float *x = nullptr, *y = nullptr;
            std::vector<float> hx(8 * 256), hy(8 * 256);
            uint32_t seed = 77777u;
            for (auto& v : hx) v = gauss(seed);
            cudaMalloc(&x, hx.size() * 4); cudaMalloc(&y, hx.size() * 4);
            cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
            tqt_rot128_fwd_cuda(x, y, 8, nullptr);
            tqt_rot128_inv_cuda(y, y, 8, nullptr);
            cudaDeviceSynchronize();
            cudaMemcpy(hy.data(), y, hy.size() * 4, cudaMemcpyDeviceToHost);
            float m = 0.0f;
            for (size_t i = 0; i < hx.size(); ++i) m = std::max(m, std::fabs(hx[i] - hy[i]));
            cudaFree(x); cudaFree(y);
            std::snprintf(buf, sizeof buf, "T3 R128 inv(fwd(x)) == x (max_err=%.2e)", m);
            check(m < 1e-5f, buf);
        }
        // T4: direct (unstaged) encode of 128 cells; the gather reads TQT for every cell >= 64 (no stage: sealed_end unused)
        {
            d.reset();
            kv_append_tqt_batch(kv, d.k, d.v, nullptr, nullptr, nullptr, nullptr, nullptr, d.pt, 0, 192, d.K, d.V, d.s, nullptr);
            const int bph = (int) kv_tqt_bytes_per_head(kv, 256);
            std::vector<uint8_t> hk(d.pool_b);
            cudaDeviceSynchronize();
            cudaMemcpy(hk.data(), d.k, d.pool_b, cudaMemcpyDeviceToHost);
            const int32_t hpt[4] = {3, 1, 0, 2};
            double sig = 0, err = 0;
            for (int t = 64; t < 192; ++t)
                for (int h = 0; h < 2; ++h) {
                    float out[256];
                    host_decode_head(kv, hk.data() + (size_t) ((hpt[t / 64] * 2 + h) * 64 + t % 64) * bph, out);
                    for (int i = 0; i < 256; ++i) {
                        const double o = d.hK[(size_t) t * 512 + h * 256 + i];
                        sig += o * o; err += (o - out[i]) * (o - out[i]);
                    }
                }
            const double sq = 10.0 * std::log10(sig / std::max(err, 1e-30));
            std::snprintf(buf, sizeof buf, "T4 KV=%d direct Viterbi encode (no mean centering) SQNR %.2f dB", kv, sq);
            check(sq >= 3.0, buf);   // DC-biased data without centering: low but finite; T8 shows the centered gain
        }
        // T6
        d.reset();
        d.batch(0, 50);
        const int se50 = d.sealed_end();
        for (int p = 50; p < 80; ++p) d.window(p, 1, d.Kat(p), d.Vat(p));
        std::snprintf(buf, sizeof buf, "T6 KV=%d stage + boundary seal: se50=%d se80=%d, sink [0,64) and open [64,80) exact", kv, se50, d.sealed_end());
        check(se50 == 0 && d.sealed_end() == 64 && d.exact(0, 80), buf);
        // T7
        d.reset();
        d.batch(0, 62);
        d.window(62, 4, d.poison, d.poison);
        d.window(62, 1, d.Kat(62), d.Vat(62));
        d.window(63, 1, d.Kat(63), d.Vat(63));
        d.window(64, 1, d.Kat(64), d.Vat(64));
        std::snprintf(buf, sizeof buf, "T7 KV=%d poisoned draft window rolled back across the boundary: se=%d, [0,65) exact", kv, d.sealed_end());
        check(d.sealed_end() == 64 && d.exact(0, 65), buf);
        // T8
        d.reset();
        d.batch(0, 50);
        d.batch(50, 200);
        const double sq8 = d.sqnr(64, 192);
        std::snprintf(buf, sizeof buf, "T8 KV=%d continuation [0,50)+[50,250): se=%d, sealed [64,192) SQNR %.2f dB, tail exact", kv, d.sealed_end(), sq8);
        check(d.sealed_end() == 192 && sq8 >= (kv == 5 ? 20.0 : 17.5) && d.exact(192, 250) && d.exact(0, 64), buf);
        // T9
        kv_append_tqt_batch(kv, d.k, d.v, d.kmu, d.vmu, d.sk, d.sv, d.ctl, d.pt, 94, 50, d.Kat(94), d.Vat(94), d.s, nullptr);
        const double sq9 = d.sqnr(64, 94);
        std::snprintf(buf, sizeof buf, "T9 KV=%d rewind to 94 in sealed block 1: se=%d, hydrated [64,94) SQNR %.2f dB", kv, d.sealed_end(), sq9);
        check(d.sealed_end() == 128 && sq9 >= (kv == 5 ? 20.0 : 17.5), buf);
        // T10
        d.reset();
        d.batch(0, 120);
        d.window(120, 9, d.poison, d.poison);
        d.batch(120, 6);
        std::snprintf(buf, sizeof buf, "T10 KV=%d rejected-draft seal then batched re-read at 120: se=%d, stage [64,126) exact", kv, d.sealed_end());
        check(d.sealed_end() == 64 && d.stage_exact(64, 62) && d.exact(0, 126), buf);
        // T11
        d.reset();
        d.batch(0, 200);
        d.window(70, 1, d.Kat(70), d.Vat(70));
        const double sq11 = d.sqnr(64, 70);
        std::snprintf(buf, sizeof buf, "T11 KV=%d verify-window rewind across 2 blocks: se=%d, [64,70) hydrated SQNR %.2f dB", kv, d.sealed_end(), sq11);
        check(d.sealed_end() == 64 && sq11 >= (kv == 5 ? 20.0 : 17.5), buf);
        // T12
        d.reset();
        d.batch(0, 200);
        d.window(200, 1, d.Kat(200), d.Vat(200));
        for (int p = 128; p < 136; ++p) d.window(p, 1, d.Kat(p), d.Vat(p));
        d.batch(30, 4);
        std::snprintf(buf, sizeof buf, "T12 KV=%d rewind into block 0: stage rows [0,34) from the sink, bit for bit (se=%d)", kv, d.sealed_end());
        check(d.sealed_end() == 0 && d.stage_exact(0, 34), buf);
    }
    if (g_fail == 0) {
        std::printf("KV_TQT_TEST_OK %d checks\n", g_pass);
        return 0;
    }
    std::printf("KV_TQT_TEST_FAIL %d passed, %d failed\n", g_pass, g_fail);
    return 1;
}
