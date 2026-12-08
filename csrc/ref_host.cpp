// ref_host.cpp - see ref_host.hpp.  Host only (g++ -std=c++20 -O2 -ffp-contract=off).
#include "ref_host.hpp"

#include "tqt_sub4_ref.hpp"

#include <chrono>
#include <cstring>

namespace {
template <int KV>
double enc(const float* w, int nblk, int n_cand, RefOut* out) {
    const auto t0 = std::chrono::steady_clock::now();
    for (int b = 0; b < nblk; ++b) {
        const sub4::Encoded e = sub4::encode_block<KV, sub4::kC2>(w + (size_t) b * 128, true, n_cand);
        std::memcpy(out[b].B, e.B.data(), 64);
        out[b].scale = e.scale;
        out[b].sse = e.sse;
        out[b].path = e.path;
    }
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / (nblk ? nblk : 1);
}
template <int KV>
void dec(const uint8_t* codes, const uint16_t* scales, int nblk, float* out) {
    for (int b = 0; b < nblk; ++b) sub4::lane_decode_block<KV, sub4::kC2>(codes + (size_t) b * 8 * KV, scales[b], true, out + (size_t) b * 128);
}
}  // namespace

double ref_encode_c2(int kv, const float* w, int nblk, int n_cand, RefOut* out) {
    return kv == 4 ? enc<4>(w, nblk, n_cand, out) : (kv == 5 ? enc<5>(w, nblk, n_cand, out) : enc<6>(w, nblk, n_cand, out));
}
void ref_lane_decode_c2(int kv, const uint8_t* codes, const uint16_t* scales, int nblk, float* out) {
    if (kv == 4) dec<4>(codes, scales, nblk, out);
    else if (kv == 5) dec<5>(codes, scales, nblk, out);
    else dec<6>(codes, scales, nblk, out);
}
