#pragma once

#include <cstdlib>
#include <string>

namespace easygraph {

inline bool& gpu_suppressed_on_thread() {
    static thread_local bool suppressed = false;
    return suppressed;
}

class ScopedCpuDispatch {
public:
    ScopedCpuDispatch() : previous_(gpu_suppressed_on_thread()) {
        gpu_suppressed_on_thread() = true;
    }

    ~ScopedCpuDispatch() { gpu_suppressed_on_thread() = previous_; }

    ScopedCpuDispatch(const ScopedCpuDispatch&) = delete;
    ScopedCpuDispatch& operator=(const ScopedCpuDispatch&) = delete;

private:
    bool previous_;
};

inline bool gpu_dispatch_enabled() {
    if (gpu_suppressed_on_thread()) {
        return false;
    }
    const char* raw = std::getenv("EASYGRAPH_ENABLE_GPU");
    if (!raw) {
        return false;
    }
    // The driver may have enumerated devices before the caller disabled
    // CUDA. Preserve the CPU-only request even with a warm device cache.
    if (const char* visible = std::getenv("CUDA_VISIBLE_DEVICES")) {
        const std::string ids(visible);
        const auto begin = ids.find_first_not_of(" \t\n\r\v\f");
        if (begin == std::string::npos ||
            (ids.compare(begin, 2, "-1") == 0 &&
             ids.find_last_not_of(" \t\n\r\v\f") == begin + 1)) {
            return false;
        }
    }
    const std::string flag(raw);
    return flag == "1" || flag == "TRUE" || flag == "true" || flag == "ON" ||
           flag == "on" || flag == "YES" || flag == "yes";
}

}  // namespace easygraph
