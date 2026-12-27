#pragma once

#include "egmgpu_host_partitions.h"
#include "egmgpu_output_conversion.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace easygraph { namespace egmgpu { namespace owned_rows {

// Only for the private NumPy output allocated by the caller. This object
// must be declared AFTER the owner and survive the worker gang including
// the failure drain. Workers borrow it until their first write.
class OutputPreparation {
    std::atomic<bool> stop_{false};
    std::mutex mu_;
    unsigned char* first_ = nullptr;
    std::size_t done_ = 0, span_ = 0;
    bool started_ = false;
    std::size_t eligible_ = 0;
    Stores mode_ = Stores::Regular;

public:
    OutputPreparation() = default;
    OutputPreparation(const OutputPreparation&) = delete;
    OutputPreparation& operator=(const OutputPreparation&) = delete;
    static bool allowed(std::size_t count) {
        if (count < (1U << 20) || count > SIZE_MAX / sizeof(double)) return false;

        // An explicit host-plan cap of one also disables optional prefetch.
        // No new thread is started even if OMP_NUM_THREADS is one.
        const char* cap = std::getenv("EGGPU_HOST_PLAN_THREADS");
        return !cap || std::strtol(cap, nullptr, 10) != 1;
    }
    void begin(double* data, std::size_t count, bool allow) {
        const char* policy = std::getenv("EGGPU_HOST_RESULT");
        if (policy && std::strcmp(policy, "auto")) {
            if (!std::strcmp(policy, "portable")) mode_ = Stores::Portable;
            else if (std::strcmp(policy, "convert"))
                throw std::invalid_argument("EGGPU_HOST_RESULT must be auto, convert or portable");
            return;
        }
#if defined(__linux__) && defined(MADV_POPULATE_WRITE)
        if (!allow || !allowed(count))
            return;
        // Only complete pages strictly within this allocation. The OS
        // creates writable mappings without modifying any input or output
        // bytes. No persistent change to the allocator or page policy.
        const long pagesize = sysconf(_SC_PAGESIZE);
        if (pagesize <= 0 || pagesize > (2L << 20)) return;
        const auto page = static_cast<std::size_t>(pagesize);
        const auto addr = reinterpret_cast<std::uintptr_t>(data);
        const auto skip = (page - addr % page) % page;
        const auto bytes = count * sizeof(double) - skip;
        eligible_ = bytes - bytes % page;
        span_ = (2U << 20) / page * page;
        first_ = reinterpret_cast<unsigned char*>(data) + skip;
#else
        (void)data; (void)count; (void)allow;
#endif
    }

    // Run on the submitting thread, between submission and the join.
    // Neither this callback nor the workers access a Python object.
    void populate() {
#if defined(__linux__) && defined(MADV_POPULATE_WRITE)
        if (!first_) return;
        std::lock_guard<std::mutex> hold(mu_);
        started_ = true;
        while (done_ < eligible_ && !stop_.load(std::memory_order_relaxed)) {
            const auto length = std::min(span_, eligible_ - done_);
            if (madvise(first_ + done_, length, MADV_POPULATE_WRITE)) break;
            done_ += length;
        }
#endif
    }

    // The first ready worker stops further lookahead. Other workers may
    // arrive concurrently, and all synchronize before publishing results.
    std::size_t finish() {
        if (!first_) return 0;
        stop_.store(true, std::memory_order_relaxed);
        std::lock_guard<std::mutex> wait(mu_);
        return done_;
    }
    Stores stores() {
        return finish() == eligible_ && eligible_ ? Stores::Streaming : mode_;
    }
    bool started() const { return started_; }
};

}}}  // namespace easygraph::egmgpu::owned_rows
