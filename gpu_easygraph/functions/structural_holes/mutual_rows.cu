#include "mutual_rows.h"
#include "../../common/buffer_cache.h"
#include "../../common/device_graph_cache.h"

#include <math_constants.h>
#include <algorithm>
#include <limits>

namespace eg_ego {
namespace {
// Accumulate rows in their canonical order, including signed or zero ties.
// Only the edge weights need to travel over the host/device link.
__global__ void scale_rows(const int* offsets, const double* ties, int n, Scale* scales) {
    const auto tid = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    for (auto i = tid; i < n; i += blockDim.x * gridDim.x) {
        double sum = 0., maximum = -CUDART_INF;
        for (int j = offsets[i]; j < offsets[i + 1]; ++j) {
            sum += ties[j];
            maximum = fmax(maximum, ties[j]);
        }
        scales[i] = {sum, maximum};
    }
}

// On bounded-degree rows this 128-bit rejection filter avoids loading most
// candidate neighbors. A matching bit is never counted without an exact match.
template <Metric metric>
__device__ __forceinline__ Totals filtered(View rows, int v, int lane) {
    const int begin = rows.offsets[v], end = rows.offsets[v+1];
    const double degree = static_cast<double>(end - begin);
    unsigned bits[4] = {};
    for (long long j = static_cast<long long>(begin) + lane; j < end; j += 32) {
        const auto key = (static_cast<unsigned>(rows.neighbors[j]) * 2654435761U) >> 25;
        bits[key >> 5] |= 1U << (key & 31);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
#if __CUDA_ARCH__ >= 800 && CUDART_VERSION >= 11000
        bits[i] = __reduce_or_sync(0xffffffff, bits[i]);
#else
        for (int d = 16; d; d >>= 1)
            bits[i] |= __shfl_xor_sync(0xffffffff, bits[i], d);
#endif
    }
    double total = 0., logs = 0.;
    for (long long j = static_cast<long long>(begin) + lane; j < end; j += 32) {
        const int u = rows.neighbors[j];
        double common = 0.;
        int pos = begin;
        for (int k = rows.offsets[u]; k < rows.offsets[u+1] && pos < end; ++k) {
            const int x = rows.neighbors[k];
            const auto key = (static_cast<unsigned>(x) * 2654435761U) >> 25;
            if (!(bits[key >> 5] & (1U << (key & 31)))) continue;
            while (pos < end && rows.neighbors[pos] < x) ++pos;
            if (pos < end && rows.neighbors[pos] == x)
                common += metric == Size ? 1. : 1. / (rows.offsets[x+1] - rows.offsets[x]);
        }
        if (metric == Size) total += degree - common;
        else {
            const auto q = (1. + common) / degree;
            const auto term = q * q;
            total += term;
            if (metric == Hierarchy && term > 0.) logs += term * log(term);
        }
    }
    return {total, logs, 0.};
}

template <Metric metric, bool unit, int width, bool filter>
__global__ void calculate(View rows, const int* selected, int length, double* output,
                          bool efficiency) {
    const auto tid = blockIdx.x * static_cast<long long>(blockDim.x) + threadIdx.x;
    const int lane = threadIdx.x & (width - 1);
    const unsigned mask = (0xffffffffU >> (32 - width)) << (threadIdx.x & (32 - width));
    const auto stride = static_cast<long long>(gridDim.x) * blockDim.x / width;
    for (long long i = tid / width; i < length; i += stride) {
        const int v = selected ? selected[i] : static_cast<int>(i);
        auto values = filter ? filtered<metric>(rows, v, lane)
                             : accumulate<metric, unit>(rows, v, lane, width);
        #pragma unroll
        for (int d = width / 2; d; d >>= 1) {
            values.score += __shfl_down_sync(mask, values.score, d, width);
            if (metric == Hierarchy)
                values.entropy += __shfl_down_sync(mask, values.entropy, d, width);
        }
        if (!lane) {
            const int degree = rows.offsets[v + 1] - rows.offsets[v];
            if (unit && metric == Size && degree) values.score /= degree;
            double value = finish<metric>(degree, values);
            // Used only for symmetric loop-free native CSR. Directed degree
            // and self-loops are handled by the host on the general path.
            if (efficiency && metric == Size) {
                const double d = unit ? static_cast<double>(degree) : rows.scale[v].sum;
                value = d == 0. ? nan("") : value / d;
            }
            output[i] = value;
        }
    }
}

template <bool unit, int width = 32, bool filter = false>
void launch(Metric metric, int blocks, View rows, const int* ids, int n, double* data,
            bool efficiency) {
    if (metric == Size)
        calculate<Size, unit, width, filter><<<blocks, 128>>>(rows, ids, n, data, efficiency);
    else if (metric == Constraint)
        calculate<Constraint, unit, width, filter><<<blocks, 128>>>(rows, ids, n, data, false);
    else
        calculate<Hierarchy, unit, width, filter><<<blocks, 128>>>(rows, ids, n, data, false);
}

struct Event {
    cudaEvent_t value = nullptr;
    ~Event() { if (value) cudaEventDestroy(value); }
};
}  // namespace

int run_cuda_csr(const std::vector<int>& offsets, const std::vector<int>& neighbors,
                 const std::vector<double>* ties, std::uint64_t generation,
                 Metric metric, const std::vector<int>& selected,
                 std::vector<double>& output, double* seconds, bool efficiency) {
    using namespace gpu_easygraph;
    if (offsets.empty() || (ties && ties->size() != neighbors.size()) ||
        static_cast<size_t>(offsets.back()) != neighbors.size())
        return EG_UNSUPPORTED_GRAPH;
    const size_t n = offsets.size() - 1;
    const size_t m = neighbors.size();
    const size_t count = selected.empty() ? n : selected.size();
    if (seconds) *seconds = 0.;
    if (n >= static_cast<size_t>(std::numeric_limits<int>::max()) ||
        m >= static_cast<size_t>(std::numeric_limits<int>::max()) ||
        count > static_cast<size_t>(std::numeric_limits<int>::max()))
        return EG_UNSUPPORTED_GRAPH;
    for (int v : selected)
        if (v < 0 || static_cast<size_t>(v) >= n) return EG_UNSUPPORTED_GRAPH;
    output.resize(count);
    if (!count || !m) {
        std::fill(output.begin(), output.end(), metric == Hierarchy ? 0. : nan(""));
        return EG_GPU_SUCC;
    }

    DeviceCsrCacheScope scope(generation);
    DeviceCsrView dev;
    int status = acquire_device_csr(offsets.data(), neighbors.data(),
                                    ties ? ties->data() : nullptr, static_cast<int>(n),
                                    static_cast<int>(m), ties != nullptr, &dev);
    if (status != EG_GPU_SUCC) return status;
    PersistentDeviceBuffer local;
    const auto scales = ties ? n * sizeof(Scale) : 0;
    const auto outputs = count * sizeof(double);
    const auto ids = selected.size() * sizeof(int);
    void* scratch = nullptr;
    const auto bytes = scales + outputs + ids;
    status = borrow_csr_scratch(dev, bytes, &scratch);
    if (status != EG_GPU_SUCC) return status;
    if (!scratch) {
        status = local.ensure_bytes(bytes);
        if (status != EG_GPU_SUCC) return status;
        scratch = local.data();
    }
    auto* scale = ties ? static_cast<Scale*>(scratch) : nullptr;
    auto* data = reinterpret_cast<double*>(static_cast<char*>(scratch) + scales);
    auto* vertices = ids ? reinterpret_cast<int*>(data + count) : nullptr;
    if (ids && cudaMemcpy(vertices, selected.data(), ids, cudaMemcpyHostToDevice) != cudaSuccess)
        return EG_GPU_DEVICE_ERR;
    const View rows{dev.d_V, dev.d_E, dev.d_W, scale};
    const int blocks = static_cast<int>(std::min<size_t>(65535, (count + 3) / 4));
    Event begin, end;
    if (seconds && (cudaEventCreate(&begin.value) != cudaSuccess ||
                    cudaEventCreate(&end.value) != cudaSuccess ||
                    cudaEventRecord(begin.value) != cudaSuccess))
        return EG_GPU_DEVICE_ERR;
    if (ties) {
        const int grid = static_cast<int>(std::min<size_t>(65535, (n + 127) / 128));
        scale_rows<<<grid, 128>>>(dev.d_V, dev.d_W, static_cast<int>(n), scale);
        if (cudaGetLastError() != cudaSuccess) return EG_GPU_DEVICE_ERR;
        launch<false>(metric, blocks, rows, vertices, static_cast<int>(count), data, efficiency);
    } else if (dev.stats.ready && dev.stats.max_degree <= 32 && dev.stats.avg_degree <= 8.) {
        // Give four very short rows a warp. The mask contains exactly the
        // eight active threads of one row, including a partial final block.
        const int grid = static_cast<int>(std::min<size_t>(65535, (count + 15) / 16));
        launch<true, 8>(metric, grid, rows, vertices, static_cast<int>(count), data, efficiency);
    } else if (dev.stats.ready && dev.stats.max_degree <= 128) {
        launch<true, 32, true>(metric, blocks, rows, vertices, static_cast<int>(count), data, efficiency);
    } else {
        launch<true>(metric, blocks, rows, vertices, static_cast<int>(count), data, efficiency);
    }
    if (cudaGetLastError() != cudaSuccess ||
        (seconds && cudaEventRecord(end.value) != cudaSuccess) ||
        cudaMemcpy(output.data(), data, outputs, cudaMemcpyDeviceToHost) != cudaSuccess)
        return EG_GPU_DEVICE_ERR;
    if (seconds) {
        float ms = 0.f;
        if (cudaEventElapsedTime(&ms, begin.value, end.value) != cudaSuccess)
            return EG_GPU_DEVICE_ERR;
        *seconds = static_cast<double>(ms) * .001;
    }
    return EG_GPU_SUCC;
}
}  // namespace eg_ego
