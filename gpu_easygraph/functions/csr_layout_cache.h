#pragma once

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__CUDA__)
#include <vector>

#include "csr_h2d_source.h"
#include "device_graph_cache.h"
#endif

namespace gpu_easygraph {

// Derived layouts can share a graph generation but use different CSR
// arrays or weight columns. Addresses alone can be reused after mutation.
struct CsrLayoutKey {
    std::uint64_t graph_id = 0;
    const int* V = nullptr;
    const int* E = nullptr;
    const double* W = nullptr;
    int n = 0, m = 0;
    int v0 = 0, vn = 0, e0 = 0, em = 0;
    std::uint64_t w0 = 0, wm = 0;

    CsrLayoutKey() = default;
    CsrLayoutKey(std::uint64_t id, const int* rows, const int* cols,
                 int nodes, int edges, const double* weights = nullptr)
        : graph_id(id), V(rows), E(cols), W(weights), n(nodes), m(edges) {
        if (n <= 0 || m <= 0) return;
        v0 = V[0];
        vn = V[n];
        e0 = E[0];
        em = E[m - 1];
        if (W) {
            std::memcpy(&w0, W, sizeof(double));
            std::memcpy(&wm, W + m - 1, sizeof(double));
        }
    }

    bool matches(const CsrLayoutKey& other) const {
        return graph_id != 0 && graph_id == other.graph_id &&
               V == other.V && E == other.E && W == other.W &&
               n == other.n && m == other.m && v0 == other.v0 && vn == other.vn &&
               e0 == other.e0 && em == other.em && w0 == other.w0 && wm == other.wm;
    }
};

struct CsrLayoutCache {
    CsrLayoutKey host;
    int uploaded_device = -1;

    // A failed rebuild must leave neither the old nor the new layout usable.
    bool begin_rebuild(const CsrLayoutKey& key) {
        if (host.matches(key)) return false;
        host = CsrLayoutKey();
        uploaded_device = -1;
        return true;
    }

    // Invalidate before any allocation can replace a buffer. Only the
    // successful caller may publish the device again.
    bool begin_upload(int device) {
        const bool needed = uploaded_device != device;
        uploaded_device = -1;
        return needed;
    }
};

#if defined(__CUDACC__) || defined(__CUDA__)
// With no graph ID the registry reuses storage but counts and copies every upload.
inline int acquire_topology(const int* V, const int* E, int n, int m, DeviceCsrView& view) {
    return acquire_device_csr(V, E, nullptr, n, m, false, &view);
}

// Derived host arrays may be resized on the next call. Finish each
// registration within its copy, including when a later allocation fails.
template <typename T>
inline int upload_layout_array(T* dest, const std::vector<T>& source,
                               PersistentPinnedBuffer& staging) {
    if (source.empty()) return EG_GPU_SUCC;
    const T* data = nullptr;
    bool registered = false;
    const int status = prepare_csr_h2d_source(
        source.data(), source.size(), staging, &data, &registered);
    if (status != EG_GPU_SUCC) return status;
    const auto copy = cudaMemcpy(dest, data, source.size() * sizeof(T), cudaMemcpyHostToDevice);
    const int released = release_csr_h2d_source(data, registered);
    if (copy == cudaErrorMemoryAllocation) return EG_GPU_FAILED_TO_ALLOCATE_DEVICE_MEM;
    return copy == cudaSuccess ? released : EG_GPU_DEVICE_ERR;
}
#endif

} // namespace gpu_easygraph
