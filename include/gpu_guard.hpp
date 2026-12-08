// gpu_guard.hpp — Portable GPU opt-out guard called before any CUDA entrypoint.
// Set `TQT_FORBID_GPU=1` to refuse GPU initialization deterministically during CPU-only tests.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace sub4 {

/// Returns true if GPU execution is explicitly forbidden via `TQT_FORBID_GPU=1`.
inline bool gpu_refused(const char* /*host_override*/ = nullptr, const char* env_override = nullptr) {
    const char* f = env_override ? env_override : std::getenv("TQT_FORBID_GPU");
    const bool forbid = (f != nullptr) && (std::strcmp(f, "1") == 0);
    if (forbid) {
        std::fprintf(stderr, "REFUSED: GPU execution disabled by TQT_FORBID_GPU=1\n");
    }
    return forbid;
}

}  // namespace sub4
