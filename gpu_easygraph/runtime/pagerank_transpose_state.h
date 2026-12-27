#pragma once
#include "pagerank_cusparse_transpose.h"
#include "pagerank_transpose_policy.h"
#include <cuda_runtime_api.h>
#include <cusparse.h>
#include <chrono>
#include <stdexcept>
#include <string>

namespace gpu_easygraph { namespace runtime {
// The conversion is synchronized. Use its dead input buffer for output
// hashes without allocating a second GPU workspace.
void digest_converted_pages(const void* device_data, const void* host,
                            std::size_t bytes, void* scratch, std::size_t capacity,
                            cudaStream_t stream, ConvertedPageDigests::Column& column,
                            PageRankDigestMetrics& metrics);

namespace {
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b-a).count();
}
void cuda_check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
void sparse_check(cusparseStatus_t code) {
    if (code != CUSPARSE_STATUS_SUCCESS)
        throw std::runtime_error(std::string("PageRank cuSPARSE transpose: ") + cusparseGetErrorString(code));
}
struct ScratchExhausted : std::runtime_error {
    ScratchExhausted() : std::runtime_error("PageRank transpose temporary memory exhausted") {}
};
struct TemporaryState {
    TemporaryState() { buffers.reserve(9); }
    int previous_device = -1;
    cudaStream_t stream = nullptr;
    cusparseHandle_t handle = nullptr;
    std::vector<void*> buffers;
    void* allocate(std::size_t bytes) {
        if (!bytes) return nullptr;
        void* pointer = nullptr;
        const auto status = cudaMalloc(&pointer, bytes);
        if (status == cudaErrorMemoryAllocation) throw ScratchExhausted();
        cuda_check(status);
        buffers.push_back(pointer); return pointer;
    }
    void release() {
        for (auto& pointer : buffers) {
            cuda_check(cudaFree(pointer)); pointer = nullptr;
        }
        if (handle) { sparse_check(cusparseDestroy(handle)); handle = nullptr; }
        if (stream) { cuda_check(cudaStreamDestroy(stream)); stream = nullptr; }
        if (previous_device >= 0) {
            cuda_check(cudaSetDevice(previous_device)); previous_device = -1;
        }
    }
    ~TemporaryState() {
        // Exception cleanup must also restore the caller's thread-local device.
        for (void* pointer : buffers) if (pointer) cudaFree(pointer);
        if (handle) cusparseDestroy(handle);
        if (stream) cudaStreamDestroy(stream);
        if (previous_device >= 0) cudaSetDevice(previous_device);
    }
};
}

}}  // namespace gpu_easygraph::runtime
