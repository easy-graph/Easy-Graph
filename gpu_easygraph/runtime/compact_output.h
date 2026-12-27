#pragma once

#include <cstddef>
#include <cstdint>
#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace gpu_easygraph {
namespace compact {

constexpr int packed_path_min_rows = 1 << 18;

// A large, dense path vector is overwritten in full by one device. Give it a
// private, aligned mapping so first writes can use large pages. The NumPy base
// owns this mapping independently of the GPU, graph, reader and other results.
// The first use is pageable. A reader can register a returned
// slot on reuse and must unregister it before giving up the layout.
class PathStorage {
#if defined(__linux__) && defined(MADV_HUGEPAGE) && defined(MADV_POPULATE_WRITE)
    static constexpr std::size_t threshold = 16u << 20;
    static constexpr std::size_t alignment = 2u << 20;
    void* mapping_ = nullptr;
    std::size_t length_ = 0;
#endif

public:
    PathStorage() = default;
    PathStorage(const PathStorage&) = delete;
    PathStorage& operator=(const PathStorage&) = delete;
    ~PathStorage() {
#if defined(__linux__) && defined(MADV_HUGEPAGE) && defined(MADV_POPULATE_WRITE)
        if (mapping_) ::munmap(mapping_, length_);
#endif
    }

    // Sizes come from a validated int32 CSR with at most 2^27 vertices.
    static bool supported(std::size_t bytes, bool paired = false) {
#if defined(__linux__) && defined(MADV_HUGEPAGE) && defined(MADV_POPULATE_WRITE)
        return bytes >= (paired ? 256u << 10 : threshold) && bytes <= (std::size_t{1} << 30);
#else
        (void)bytes;
        (void)paired;
        return false;
#endif
    }

    std::size_t mapped_bytes() const {
#if defined(__linux__) && defined(MADV_HUGEPAGE) && defined(MADV_POPULATE_WRITE)
        return length_;
#else
        return 0;
#endif
    }

    void* allocate(std::size_t bytes) {
#if defined(__linux__) && defined(MADV_HUGEPAGE) && defined(MADV_POPULATE_WRITE)
        if (!supported(bytes, true) || mapping_) return nullptr;
        // Only the used portion is touched. The alignment slack is virtual.
        length_ = bytes + (bytes >= threshold ? alignment : 0);
        void* base = ::mmap(nullptr, length_, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) return nullptr;
        if (!base) {
            ::munmap(base, length_);
            return nullptr;
        }
        mapping_ = base;
        if (bytes < threshold) return base;
        const auto address = reinterpret_cast<std::uintptr_t>(base);
        const auto skip = (alignment - address % alignment) % alignment;
        auto* start = static_cast<unsigned char*>(base) + skip;
        // Hints may be disabled on this kernel. Ordinary page faults are fine.
        ::madvise(start, bytes, MADV_HUGEPAGE);
        return start;
#else
        (void)bytes;
        return nullptr;
#endif
    }

    // Run after the asynchronous kernel launch, before its stream's copy.
    // Restrict the hint to full pages inside the destination even on fallback
    // arrays allocated by NumPy. A failed hint never suppresses the transfer.
    static void prepare(void* dest, std::size_t bytes) {
#if defined(__linux__) && defined(MADV_HUGEPAGE) && defined(MADV_POPULATE_WRITE)
        if (!supported(bytes)) return;
        const long size = ::sysconf(_SC_PAGESIZE);
        if (size <= 0 || static_cast<std::size_t>(size) > bytes) return;
        const auto page = static_cast<std::size_t>(size);
        const auto address = reinterpret_cast<std::uintptr_t>(dest);
        const auto skip = (page - address % page) % page;
        const auto complete = (bytes - skip) / page * page;
        if (complete) {
            ::madvise(static_cast<unsigned char*>(dest) + skip, complete,
                      MADV_POPULATE_WRITE);
        }
#else
        (void)dest;
        (void)bytes;
#endif
    }
};

}  // namespace compact
}  // namespace gpu_easygraph
