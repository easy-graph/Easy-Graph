#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <future>
#include <system_error>
#include <vector>

namespace easygraph {
namespace egmgpu {

// One cap for native host tasks, also on builds without OpenMP.
inline std::size_t host_worker_cap(std::size_t cap) {
    if (const char* value = std::getenv("EGGPU_HOST_PLAN_THREADS")) {
        const long requested = std::strtol(value, nullptr, 10);
        if (requested > 0) cap = static_cast<std::size_t>(std::min(requested, 8L));
    }
    if (const char* value = std::getenv("OMP_NUM_THREADS")) {
        const long omp = std::strtol(value, nullptr, 10);
        if (omp > 0) cap = std::min(cap, static_cast<std::size_t>(omp));
    }
    return cap;
}

// A rank owns a complete, independent payload. Never split a hash stream
// or re-order the input of a reduction. Avoid a second worker for tiny plans.
inline std::size_t host_partition_width(std::size_t ranks, std::size_t bytes) {
    if (ranks < 2 || bytes < (4U << 20)) return 1;
    return std::min(ranks, host_worker_cap(2));
}

template <class Function>
std::size_t host_partition_tasks(std::size_t tasks, std::size_t bytes, Function function,
                                 std::size_t busy = 0) {
    // Count any workers still running an earlier part of this same plan.
    const auto slots = host_partition_width(tasks + busy, bytes);
    const auto width = slots > busy ? slots - busy : std::size_t(1);
    if (width == 1) {
        for (std::size_t i = 0; i < tasks; ++i) function(i);
        return tasks ? 1 : 0;
    }
    std::atomic<std::size_t> cursor(0);
    auto consume = [&]() {
        while (true) {
            const auto i = cursor.fetch_add(1, std::memory_order_relaxed);
            if (i >= tasks) return;
            function(i);
        }
    };
    // Futures are destroyed before the cursor and the borrowed closure.
    // Exception paths therefore finish every live task before unwinding.
    std::vector<std::future<void>> workers;
    workers.reserve(width - 1);
    for (std::size_t i = 1; i < width; ++i) {
        try {
            workers.push_back(std::async(std::launch::async, consume));
        } catch (const std::system_error&) {
            break;  // The caller can finish the remaining work alone.
        }
    }
    consume();
    for (auto& worker : workers) worker.get();
    return 1 + workers.size();
}

}  // namespace egmgpu
}  // namespace easygraph
