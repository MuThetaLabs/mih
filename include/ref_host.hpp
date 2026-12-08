// ref_host.hpp - the CPU reference (include/tqt_sub4_ref.hpp) behind a plain host interface, so that the GPU
// test (.cu) never compiles reference code with nvcc: tests/ref_host.cpp is built by g++ -ffp-contract=off exactly as
// the CPU self-tests are.
#pragma once

#include <cstdint>

struct RefOut {
    uint8_t B[64];  // 8 kv bytes used
    uint16_t scale;
    double sse;
    float path;
};

/// reference encode_block<kv, c2>(w, rot = 1, n_cand) of nblk blocks; returns ms per block (one thread)
double ref_encode_c2(int kv, const float* w, int nblk, int n_cand, RefOut* out);
/// the decode kernel's lane schedule on the CPU (rotation on): nblk blocks -> 128 nblk floats
void ref_lane_decode_c2(int kv, const uint8_t* codes, const uint16_t* scales, int nblk, float* out);
