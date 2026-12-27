#include "partitioned/pagerank_partitioned.cuh"
#include "partitioned/pagerank_weights.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace gpu_easygraph {
namespace partitioned {
namespace {

__device__ double atomic_add_double(double* address, double value) {
#if __CUDA_ARCH__ >= 600
    return atomicAdd(address, value);
#else
    unsigned long long* raw = reinterpret_cast<unsigned long long*>(address);
    unsigned long long old = *raw;
    unsigned long long assumed = 0;
    do {
        assumed = old;
        old = atomicCAS(
            raw, assumed,
            __double_as_longlong(value + __longlong_as_double(assumed)));
    } while (old != assumed);
    return __longlong_as_double(old);
#endif
}

// The pull launch has 256 threads. All lanes participate, including the
// incomplete final block, so one block publishes one residual update.
__device__ void block_sum(double value, double* scalar, double* partials) {
    __shared__ double warp_totals[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffU, value, offset);
    }
    if (lane == 0) warp_totals[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = lane < 8 ? warp_totals[lane] : 0.0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffffU, value, offset);
        }
        if (lane == 0) {
            if (partials) partials[blockIdx.x] = value;
            else atomic_add_double(scalar, value);
        }
    }
}

__global__ void initialize_kernel(double* values, std::size_t count, double value) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) values[index] = value;
}

__global__ void peer_halo_kernel(
    const double* owner, const int* source, const int* destination,
    std::size_t count, double* contribution) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) contribution[destination[index]] = owner[source[index]];
}

__global__ void contribution_kernel(
    const double* rank,
    const double* out_weight,
    double* contribution,
    std::size_t count,
    double* dangling_sum, double* partials, bool sum_dangling) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double dangling = 0.0;
    bool is_dangling = false;
    if (index < count) {
        const double denominator = out_weight[index];
        is_dangling = denominator == 0.0;
        if (!is_dangling) {
            contribution[index] = page_rank_contribution(rank[index], denominator);
        } else {
            contribution[index] = 0.0;
            dangling = rank[index];
        }
    }
    if (!sum_dangling) return;
    if (partials) {
        block_sum(dangling, nullptr, partials);
        return;
    }
    // Most graph rows are not dangling. Such warps skip both the reduction
    // and the atomic; mixed warps publish a single sum instead of per vertex.
    if (__ballot_sync(0xffffffffU, is_dangling) != 0U) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            dangling += __shfl_down_sync(0xffffffffU, dangling, offset);
        }
        if ((threadIdx.x & 31) == 0) atomic_add_double(dangling_sum, dangling);
    }
}

template <bool Weighted, bool Normalize = false>
__global__ void pull_kernel(
    const int* offsets,
    const int* sources,
    const double* weights,
    const double* contribution,
    const double* current,
    double* next,
    std::size_t count,
    double alpha,
    double base,
    double* residual,
    bool split_heavy_rows, double* partials) {
    const std::size_t row =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double local_residual = 0.0;
    if (row < count && (!split_heavy_rows || offsets[row + 1U] - offsets[row] < kPageRankHeavyRowDegree)) {
        double incoming = 0.0;
        for (int edge = offsets[row]; edge < offsets[row + 1U]; ++edge) {
            const int source = sources[edge];
            if (Normalize)
                incoming += current[source] * page_rank_fraction(weights[edge], contribution[source]);
            else if (Weighted) incoming += page_rank_weighted_term(contribution[source], weights[edge]);
            else incoming += contribution[source];
        }
        const double value = base + alpha * incoming;
        next[row] = value;
        local_residual = fabs(value - current[row]);
    }
    block_sum(local_residual, residual, partials);
}

template <bool Weighted>
__global__ void pull_heavy_rows_kernel(
    const int* offsets, const int* sources, const double* weights,
    const double* contribution, const double* current, double* next,
    const int* heavy_rows, std::size_t heavy_count,
    double alpha, double base, double* residual, double* partials) {
    const std::size_t work = static_cast<std::size_t>(blockIdx.x) * 8U + threadIdx.x / 32U;
    const unsigned int lane = threadIdx.x & 31U;
    double incoming = 0.0;
    const int row = work < heavy_count ? heavy_rows[work] : -1;
    if (row >= 0) {
        for (std::size_t edge = static_cast<std::size_t>(offsets[row]) + lane;
             edge < static_cast<std::size_t>(offsets[row + 1]); edge += 32U) {
            if (Weighted) incoming += page_rank_weighted_term(contribution[sources[edge]], weights[edge]);
            else incoming += contribution[sources[edge]];
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        incoming += __shfl_down_sync(0xffffffffU, incoming, offset);
    }
    double local_residual = 0.0;
    if (row >= 0 && lane == 0U) {
        const double value = base + alpha * incoming;
        next[row] = value;
        local_residual = fabs(value - current[row]);
    }
    block_sum(local_residual, residual, partials);
}

// Fixed subwarps cover every destination row. All lanes stay active for the
// block residual reduction, including the incomplete final row group.
template <bool Weighted, int Width>
__global__ void pull_vector_rows_kernel(
    const int* offsets, const int* sources, const double* weights,
    const double* contribution, const double* current, double* next,
    std::size_t count, double alpha, double base, double* residual, double* partials) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t row = tid / Width;
    const int lane = threadIdx.x % Width;
    double incoming = 0.0;
    if (row < count) {
        for (std::size_t edge = static_cast<std::size_t>(offsets[row]) + lane;
             edge < static_cast<std::size_t>(offsets[row + 1U]); edge += Width) {
            if (Weighted) incoming += page_rank_weighted_term(contribution[sources[edge]], weights[edge]);
            else incoming += contribution[sources[edge]];
        }
    }
    for (int offset = Width / 2; offset > 0; offset >>= 1)
        incoming += __shfl_down_sync(0xffffffffU, incoming, offset, Width);
    double local_residual = 0.0;
    if (row < count && lane == 0) {
        const double value = base + alpha * incoming;
        next[row] = value;
        local_residual = fabs(value - current[row]);
    }
    block_sum(local_residual, residual, partials);
}

void check_launch(const char* operation) {
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + " failed: " + cudaGetErrorString(status));
    }
}

unsigned int grid_size(std::size_t count) {
    const std::size_t blocks = (count + 255U) / 256U;
    return static_cast<unsigned int>(blocks == 0 ? 1U : blocks);
}

// A fixed reduction tree makes dangling mass and stopping decisions
// independent of CTA arrival order. The final pass reads at most one
// double per 2,048 partials on large inputs. Scratch belongs to the
// caller's existing exclusive worker workspace and is not graph state.
constexpr std::size_t kDirectFold = 4096;
constexpr std::size_t kFoldChunk = 2048;

std::size_t groups_for(std::size_t size) {
    return size <= kDirectFold ? 1U : (size + kFoldChunk - 1U) / kFoldChunk;
}

std::size_t sum_storage(std::size_t size) {
    return size + (size > kDirectFold ? groups_for(size) : 0U);
}

__global__ void fold_sums(const double* input, std::size_t size, double* result) {
    double value = 0.0;
    const auto stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < size; i += stride)
        value += input[i];
    block_sum(value, nullptr, result);
}

void reduce_partials(
    double* buffer, std::size_t size, double* result, cudaStream_t stream) {
    if (!buffer) return;
    if (size > kDirectFold) {
        const auto groups = groups_for(size);
        fold_sums<<<static_cast<unsigned>(groups), 256, 0, stream>>>(
            buffer, size, buffer + size);
        check_launch("partitioned PageRank partial group sum");
        buffer += size;
        size = groups;
    }
    fold_sums<<<1, 256, 0, stream>>>(buffer, size, result);
    check_launch("partitioned PageRank final sum");
}

std::size_t pull_blocks(std::size_t count, std::size_t heavy_count,
                        const std::string& policy) {
    if (policy == "split") return grid_size(count) + (heavy_count + 7U) / 8U;
    if (policy == "vector8") return grid_size(count * 8U);
    if (policy == "vector16") return grid_size(count * 16U);
    if (policy == "vector32") return grid_size(count * 32U);
    throw std::invalid_argument("EGMGPU_PAGERANK_PULL must be split, vector8, vector16 or vector32");
}

std::string pull_policy() {
    const char* setting = std::getenv("EGMGPU_PAGERANK_PULL");
    return setting ? setting : "split";
}

void clear_scalar(double* scalar, cudaStream_t stream) {
    const auto clear = cudaMemsetAsync(scalar, 0, sizeof(double), stream);
    if (clear != cudaSuccess)
        throw std::runtime_error(std::string("clear PageRank sum failed: ") +
                                 cudaGetErrorString(clear));
}

void check_capacity(double* partials, std::size_t capacity, std::size_t blocks) {
    if (partials && capacity < sum_storage(blocks))
        throw std::invalid_argument("Insufficient ordered PageRank reduction space");
}

template <bool Weighted>
void launch_pull_rows(
    const int* offsets, const int* sources, const double* weights,
    const double* contribution, const double* current, double* next,
    std::size_t count, double alpha, double base, double* residual,
    cudaStream_t stream, const int* heavy_rows, std::size_t heavy_count,
    const std::string& policy, double* partials) {
    if (policy != "split") {
        if (policy == "vector8")
            pull_vector_rows_kernel<Weighted, 8><<<grid_size(count * 8U), 256, 0, stream>>>(
                offsets, sources, weights, contribution, current, next, count, alpha, base, residual, partials);
        else if (policy == "vector16")
            pull_vector_rows_kernel<Weighted, 16><<<grid_size(count * 16U), 256, 0, stream>>>(
                offsets, sources, weights, contribution, current, next, count, alpha, base, residual, partials);
        else if (policy == "vector32")
            pull_vector_rows_kernel<Weighted, 32><<<grid_size(count * 32U), 256, 0, stream>>>(
                offsets, sources, weights, contribution, current, next, count, alpha, base, residual, partials);
        else throw std::invalid_argument("EGMGPU_PAGERANK_PULL must be split, vector8, vector16 or vector32");
        check_launch("partitioned PageRank vector pull");
        return;
    }
    pull_kernel<Weighted><<<grid_size(count), 256, 0, stream>>>(
        offsets, sources, weights, contribution, current, next, count,
        alpha, base, residual, heavy_count != 0U, partials);
    check_launch("partitioned PageRank pull");
    if (heavy_count != 0U) {
        pull_heavy_rows_kernel<Weighted><<<static_cast<unsigned int>((heavy_count + 7U) / 8U), 256, 0, stream>>>(
            offsets, sources, weights, contribution, current, next,
            heavy_rows, heavy_count, alpha, base, residual,
            partials ? partials + grid_size(count) : nullptr);
        check_launch("partitioned PageRank heavy row pull");
    }
}

}  // namespace

// With all sources local a borderline step can use the original ranks
// and totals directly. Reuse the scalar pull and its reduction workspace.
void recheck_local_page_rank_rows(
    const int* offsets, const int* sources, const double* weights, const double* totals,
    const double* current, double* next, std::size_t count, double alpha, double base,
    double* residual, cudaStream_t stream, double* partials) {
    const auto blocks = grid_size(count);
    if (!partials) clear_scalar(residual, stream);
    pull_kernel<true, true><<<blocks, 256, 0, stream>>>(
        offsets, sources, weights, totals, current, next, count, alpha, base,
        residual, false, partials);
    check_launch("partitioned PageRank local residual check");
    reduce_partials(partials, blocks, residual, stream);
}

void gather_peer_page_rank_halo(
    const double* owner_contribution, const int* source_local,
    const int* destination_local, std::size_t count,
    double* contribution, cudaStream_t stream) {
    if (count == 0) return;
    peer_halo_kernel<<<grid_size(count), 256, 0, stream>>>(
        owner_contribution, source_local, destination_local, count, contribution);
    check_launch("partitioned PageRank peer halo gather");
}

std::size_t page_rank_sum_storage(std::size_t owned_count, std::size_t heavy_count) {
    if (!owned_count) return 0;
    return sum_storage(pull_blocks(owned_count, heavy_count, pull_policy()));
}

void initialize_owned_rank(
    double* rank, std::size_t owned_count, double value, cudaStream_t stream) {
    if (owned_count == 0) return;
    if (!rank) {
        throw std::invalid_argument("PageRank initialization requires owned vertices");
    }
    initialize_kernel<<<grid_size(owned_count), 256, 0, stream>>>(
        rank, owned_count, value);
    check_launch("partitioned PageRank initialization");
}

void prepare_page_rank_contribution(
    const double* rank,
    const double* out_weight,
    double* contribution,
    std::size_t owned_count,
    double* dangling_sum,
    cudaStream_t stream, double* partials, std::size_t capacity, bool has_dangling) {
    if (!dangling_sum ||
        (owned_count != 0 && (!rank || !out_weight || !contribution))) {
        throw std::invalid_argument("invalid partitioned PageRank contribution");
    }
    if (!owned_count || !partials || !has_dangling)
        clear_scalar(dangling_sum, stream);
    if (owned_count != 0) {
        const auto blocks = grid_size(owned_count);
        check_capacity(partials, capacity, blocks);
        contribution_kernel<<<blocks, 256, 0, stream>>>(
            rank, out_weight, contribution, owned_count, dangling_sum, partials, has_dangling);
        check_launch("partitioned PageRank contribution");
        if (has_dangling) reduce_partials(partials, blocks, dangling_sum, stream);
    }
}

void pull_page_rank_rows(
    const int* incoming_offsets,
    const int* incoming_sources,
    const double* incoming_weights,
    const double* local_contribution,
    const double* current_rank,
    double* next_rank,
    std::size_t owned_count,
    double alpha,
    double base,
    double* residual,
    cudaStream_t stream,
    const int* heavy_rows,
    std::size_t heavy_row_count, double* partials, std::size_t capacity) {
    if (!residual ||
        (owned_count != 0 &&
         (!incoming_offsets || !local_contribution || !current_rank ||
          !next_rank))) {
        throw std::invalid_argument("invalid partitioned PageRank pull input");
    }
    if (!owned_count || !partials) clear_scalar(residual, stream);
    if (owned_count != 0) {
        const auto policy = pull_policy();
        const auto blocks = pull_blocks(owned_count, heavy_row_count, policy);
        check_capacity(partials, capacity, blocks);
        if (incoming_weights) {
            launch_pull_rows<true>(
                incoming_offsets, incoming_sources, incoming_weights, local_contribution,
                current_rank, next_rank, owned_count, alpha, base, residual,
                stream, heavy_rows, heavy_row_count, policy, partials);
        } else {
            launch_pull_rows<false>(
                incoming_offsets, incoming_sources, nullptr, local_contribution,
                current_rank, next_rank, owned_count, alpha, base, residual,
                stream, heavy_rows, heavy_row_count, policy, partials);
        }
        reduce_partials(partials, blocks, residual, stream);
    }
}

void pull_page_rank_rows(
    const int* incoming_offsets, const int* incoming_sources,
    const double* incoming_weights, const double* local_contribution,
    const double* current_rank, double* next_rank, std::size_t owned_count,
    double alpha, double base, double* residual, cudaStream_t stream) {
    pull_page_rank_rows(incoming_offsets, incoming_sources, incoming_weights,
        local_contribution, current_rank, next_rank, owned_count, alpha, base,
        residual, stream, nullptr, 0U);
}

}  // namespace partitioned
}  // namespace gpu_easygraph
