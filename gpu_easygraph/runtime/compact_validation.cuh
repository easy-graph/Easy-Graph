// Private to compact_workflow.cu.
// A one-shot request is admitted from the uploaded snapshot, before any
// view follows an input offset or uses a neighbor as an address. The final
// comparisons cover every arc; no sampling or hash collision can admit an
// asymmetric matrix. Row widths are independent of the host index type.
template <int Width>
__global__ void validate_rows(int n, int m, const int* ptr, const int* target,
                              const unsigned char* weight, int* info) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = tid % Width;
    int bad = 0, maximum = 0, peak = 0, cross = 0;
    const int gap = 1 + (n - 1) / 2048;
    for (int u = tid / Width; u < n; u += (blockDim.x * gridDim.x) / Width) {
        const int a = ptr[u], b = ptr[u + 1];
        if (a < 0 || b < a || b > m || (u == 0 && a) || (u == n - 1 && b != m)) {
            bad |= 1;
            continue;
        }
        if (a == b) bad |= 16;
        peak = max(peak, b - a);
        // Approximate locality for BFS only; no safety decision uses
        // these samples. The endpoints suffice because rows are sorted.
        if (!lane && a != b && !(u % gap))
            cross += u < n / 2 ? target[b - 1] >= n / 2 : target[a] < n / 2;
        for (int k = a + lane; k < b; k += Width) {
            const int v = target[k];
            if (v < 0 || v >= n || (k != a && target[k - 1] >= v)) bad |= 2;
            if (weight) {
                maximum = max(maximum, int(weight[k]));
                if (!weight[k]) bad |= 32;
            }
        }
    }
    for (int step = 16; step; step >>= 1) {
        peak = max(peak, __shfl_down_sync(0xffffffffu, peak, step));
        cross += __shfl_down_sync(0xffffffffu, cross, step);
        maximum = max(maximum, __shfl_down_sync(0xffffffffu, maximum, step));
        bad |= __shfl_down_sync(0xffffffffu, bad, step);
    }
    if ((tid & 31) == 0) {
        if (bad) atomicOr(info, bad);
        if (maximum) atomicMax(info + 1, maximum);
        if (peak) atomicMax(info + 3, peak);
        if (cross) atomicAdd(info + 4, cross);
    }
}

#include "../../easygraph/gpu/_reverse_pairs.cuh"

template <int Width>
__global__ void validate_pairs(int n, const int* ptr, const int* target,
                               const unsigned char* weight, int* info) {
    check_reverse<Width>(n, ptr, target, weight, info, nullptr);
}

// Sorted rows make the transpose canonical. Stable radix sorting by
// destination alone preserves the source order. Two vertex IDs and a byte
// fit in a key (n <= 2^27). Compare every entry, including its weight.
// The low-memory binary-search check remains exact on all other layouts.
template <bool Weighted>
__global__ void arc_keys(int n, const int* ptr, const int* col, const unsigned char* w, int shift,
                         unsigned long long* code, const unsigned long long* transposed, int* bad) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const auto mask = Weighted ? 255ull : 0ull;
    int fail = 0;
    for (int u = tid / 32; u < n; u += (gridDim.x * blockDim.x) / 32) {
        for (int j = ptr[u] + (tid & 31); j < ptr[u + 1]; j += 32) {
            const auto v = static_cast<unsigned long long>(col[j]);
            const auto c = Weighted ? w[j] : 0;
            if (!transposed)
                code[j] =
                    (v << shift) | (static_cast<unsigned long long>(u) << (Weighted ? 8 : 0)) | c;
            else {
                const auto expected =
                    (static_cast<unsigned long long>(u) << shift) | (v << (Weighted ? 8 : 0)) | c;
                const auto diff = transposed[j] ^ expected;
                if (diff & ~mask) fail |= 4;
                if (diff & mask) fail |= 8;
            }
        }
    }
    if (fail) atomicOr(bad, fail);
}

template <bool Weighted>
bool verify_transposed(int n, int m, const int* ptr, const int* col, const unsigned char* w,
                       int* bad, cudaStream_t stream) {
    if (m < (1 << 20) || m > (1 << 28) || m < 24LL * n) return false;
    using Key = unsigned long long;
    int bits = 1;
    while ((1 << bits) < n) ++bits;
    int shift = bits + (Weighted ? 8 : 0);
    std::size_t bytes = 0;
    cub::DoubleBuffer<Key> buffers(nullptr, nullptr);
    check(cub::DeviceRadixSort::SortKeys(nullptr, bytes, buffers, m, shift, shift + bits, stream));
    const auto offset = (2 * std::size_t(m) + 31) / 32 * 32;
    const auto required = offset * sizeof(Key) + bytes;
    std::size_t free = 0, total = 0;
    check(cudaMemGetInfo(&free, &total));
    if (required > free / 4) return false;
    Key* scratch = nullptr;
    const auto status = cudaMalloc(&scratch, required);
    if (status == cudaErrorMemoryAllocation) {
        cudaGetLastError();
        return false;
    }
    check(status);
    std::unique_ptr<Key, decltype(&cudaFree)> cleanup(scratch, &cudaFree);
    buffers = cub::DoubleBuffer<Key>(scratch, scratch + m);
    arc_keys<Weighted>
        <<<8192, threads, 0, stream>>>(n, ptr, col, w, shift, buffers.Current(), nullptr, bad);
    check(cudaGetLastError());
    check(cub::DeviceRadixSort::SortKeys(scratch + offset, bytes, buffers, m, shift, shift + bits,
                                         stream));
    arc_keys<Weighted>
        <<<8192, threads, 0, stream>>>(n, ptr, col, w, shift, nullptr, buffers.Current(), bad);
    check(cudaGetLastError());
    check(cudaStreamSynchronize(stream));
    return true;
}

int verify_device(int n, int m, const int* ptr, const int* col, const unsigned char* w,
                  bool directed, int* stage, cudaStream_t stream, bool& reversible, int& peak,
                  bool& distributed, bool& positive) {
    check(cudaMemsetAsync(stage, 0, 5 * sizeof(int), stream));
    const int width = m / n < 8 ? 4 : 32;
    const int blocks = std::min(8192, (n - 1) / (threads / width) + 1);
    auto get = [&](int* out) {
        check(cudaPeekAtLastError());
        check(cudaMemcpyAsync(out, stage, 5 * sizeof(int), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
    };
    if (width == 4)
        validate_rows<4><<<blocks, threads, 0, stream>>>(n, m, ptr, col, w, stage);
    else
        validate_rows<32><<<blocks, threads, 0, stream>>>(n, m, ptr, col, w, stage);
    int status[5];
    get(status);
    if (status[0] & 1) throw std::invalid_argument("Invalid compact offsets");
    if (status[0] & 2)
        throw std::invalid_argument("CSR columns must be in range, sorted and unique");
    if (!directed) {
        const bool sorted = w ? verify_transposed<true>(n, m, ptr, col, w, stage, stream)
                              : verify_transposed<false>(n, m, ptr, col, w, stage, stream);
        if (!sorted) {
            if (width == 4)
                validate_pairs<4><<<blocks, threads, 0, stream>>>(n, ptr, col, w, stage);
            else
                validate_pairs<32><<<blocks, threads, 0, stream>>>(n, ptr, col, w, stage);
        }
        get(status);
        if ((status[0] & 4) || status[2])
            throw std::invalid_argument("Undirected CSR requires symmetric rows");
        if (status[0] & 8)
            throw std::invalid_argument("Undirected CSR requires matching reverse weights");
    }
    reversible = !directed && !(status[0] & 16);
    positive = w && !(status[0] & 32);
    peak = status[3];
    const int gap = 1 + (n - 1) / 2048;
    distributed = 3 * status[4] >= 1 + (n - 1) / gap;
    return status[1];
}
