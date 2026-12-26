// gpu_guard.hpp - optional opt-in GPU execution refusal guard called before CUDA initialization.
// Refuses GPU execution when MIH_FORBID_GPU=1 or when the hostname matches MIH_FORBID_HOST.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace sub4 {

/// Returns true when GPU execution is refused via MIH_FORBID_GPU=1 or MIH_FORBID_HOST.
inline bool gpu_refused(const char* host_override = nullptr, const char* env_override = nullptr) {
    const char* f = env_override ? env_override : std::getenv("MIH_FORBID_GPU");
    const bool forbid = f && std::strcmp(f, "1") == 0;
    const char* forbid_host = std::getenv("MIH_FORBID_HOST");
    bool host_match = false;
    char host[256] = {0};
    if (forbid_host && forbid_host[0] != '\0') {
        if (host_override) {
            std::strncpy(host, host_override, sizeof(host) - 1);
        }
#if defined(_WIN32)
        else {
            host_match = true;
        }
#else
        else if (gethostname(host, sizeof(host) - 1) != 0) {
            host_match = true;
        }
#endif
        if (!host_match) {
            const std::size_t n = std::strlen(forbid_host);
            host_match = (std::strcmp(host, forbid_host) == 0) ||
                         (std::strncmp(host, forbid_host, n) == 0 && host[n] == '.');
        }
    }
    if (forbid || host_match) {
        std::fprintf(stderr, "REFUSED: GPU execution disabled by environment guard (%s)\n",
                     forbid ? "MIH_FORBID_GPU=1" : "MIH_FORBID_HOST");
    }
    return forbid || host_match;
}

}  // namespace sub4
