#include "pagerank_transpose_state.h"
#include <algorithm>
#include "../../cpp_easygraph/runtime/host_index_validation.h"
#include <cmath>
#include <future>
#include <system_error>

namespace gpu_easygraph { namespace runtime {
namespace {
// No staged data survives this call. A short copy to a second slot can
// proceed while the CPU constructs the final vector from the first slot.
class IndexDownload {
    int* pinned_ = nullptr;
    cudaStream_t stream_;
public:
    explicit IndexDownload(cudaStream_t stream) : stream_(stream) {}
    IndexDownload(const IndexDownload&) = delete;
    IndexDownload& operator=(const IndexDownload&) = delete;
    ~IndexDownload() {
        if (pinned_) {
            cudaStreamSynchronize(stream_);
            cudaFreeHost(pinned_);
        }
    }
    std::size_t copy(std::vector<int>& target, const int* device, std::size_t count,
                     std::size_t slot) {
        if (!target.empty() || target.capacity() < count || !slot)
            throw std::logic_error("invalid PageRank receive buffer");
        void* address = nullptr;
        cuda_check(cudaPeekAtLastError());
        const auto bytes = 2 * slot * sizeof(int);
        const auto status = cudaHostAlloc(&address, bytes, cudaHostAllocDefault);
        if (status == cudaErrorMemoryAllocation) {
            // Respect the original pageable path if the transient pin is
            // unavailable. Do not consume a different outstanding error.
            const auto last = cudaGetLastError();
            if (last != cudaSuccess && last != status) cuda_check(last);
            target.resize(count);
            cuda_check(cudaMemcpyAsync(target.data(), device, count * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream_));
            cuda_check(cudaStreamSynchronize(stream_));
            return 0;
        }
        cuda_check(status);
        pinned_ = static_cast<int*>(address);
        int* a = pinned_;
        int* b = a + slot;
        auto receive = [&](int* dst, std::size_t start) {
            const auto width = std::min(slot, count - start);
            cuda_check(cudaMemcpyAsync(dst, device + start, width * sizeof(int),
                                       cudaMemcpyDeviceToHost, stream_));
        };
        receive(a, 0);
        for (std::size_t i = 0; i < count; i += slot) {
            cuda_check(cudaStreamSynchronize(stream_));
            const auto next = std::min(count, i + slot);
            if (next != count) receive(b, next);
            target.insert(target.end(), a, a + (next - i));
            std::swap(a, b);
        }
        auto* data = pinned_;
        pinned_ = nullptr;
        cuda_check(cudaFreeHost(data));
        return bytes;
    }
};
}  // namespace

std::vector<PageRankHostPartition> build_whole_contiguous_page_rank_cusparse_borrowed(
    const std::vector<PageRankOutgoingView>& outgoing,
    std::uint64_t vertex_count, bool materialize_unit_weights, int logical_device,
    PageRankCuSparseTransposeMetrics* metrics, bool automatic, std::uint64_t limit_bytes,
    ConvertedPageDigests* digests, bool overlap_host,
    const ::easygraph::egmgpu::ImmutableHostArray<int>* indices) {
    if (digests) {
        digests->source = {};
        digests->weight = {};
        digests->metrics = {};
    }
    const auto begin = Clock::now();
    PageRankCuSparseTransposeMetrics measured;
    measured.logical_device = logical_device;
    auto result = make_whole_contiguous_page_rank_metadata_borrowed(outgoing, vertex_count);
    if (result.empty()) { if (metrics) *metrics = measured; return result; }
    const auto& source = outgoing.front(); auto& target = result.front();
    const bool weighted = !source.outgoing_weights.empty();
    const auto type = weighted ? CUDA_R_64F : CUDA_R_32F;
    const auto action = weighted ? CUSPARSE_ACTION_NUMERIC : CUSPARSE_ACTION_SYMBOLIC;
    const auto n = static_cast<int>(vertex_count);
    const auto m = static_cast<int>(source.outgoing_destinations.size());
    // Avoid zero-filling a complete source-index vector before its only
    // write. Two short transfers use the same stream, so the caller can
    // append block i while the DMA engine fills block i + 1.
    const bool pipeline = static_cast<std::size_t>(m) * sizeof(int) >= (16U << 20);
    // Input checks and row sums read only the borrowed CSR. They write
    // owned_out_weight, disjoint from the two receiving columns.
    auto validate = [&]() {
        // Keep the old denominator and endpoint validity contract; no random CPU
        // incoming-degree updates or scatter remain on this selected path.
        for (int row=0; row<n; ++row) {
            const int lo = source.outgoing_offsets[row], hi = source.outgoing_offsets[row+1];
            if (weighted) {
                double total = 0.0;
                for (int i = lo; i < hi; ++i) {
                    const auto w = source.outgoing_weights[i];
                    if (!(w >= 0.0)) throw std::invalid_argument("Invalid PageRank weight");
                    total += w;
                }
                if (!std::isfinite(total)) {
                    total = page_rank_overflow_total(source.outgoing_weights, lo, hi);
                    target.overflow_rows.push_back(row);
                }
                target.owned_out_weight[row] = total;
            } else {
                target.owned_out_weight[row] = hi - lo;
            }
        }
        // A cached extent belongs only to this exact immutable vector.
        // Re-check borrowed vectors from every other producer in full.
        if (indices && &indices->view() == &source.outgoing_destinations) {
            measured.borrowed_index_validation = true;
            ::easygraph::egmgpu::HostIndexValidation::require(
                *indices, n, "whole contiguous edge has invalid endpoint");
            return;
        }
        for (int destination : source.outgoing_destinations)
            if (destination < 0 || destination >= n)
                throw std::invalid_argument("whole contiguous edge has invalid endpoint");
    };
    const bool parallel = overlap_host &&
        static_cast<std::size_t>(m) * sizeof(int) >= (16U << 20);
    if (!parallel) validate();
    auto step = Clock::now(); measured.metadata_and_denominator_seconds = seconds(begin, step);
    auto now = step;
    if (!m) {
        measured.total_seconds = seconds(begin, now);
        if (metrics) *metrics = measured;
        return result;
    }
    TemporaryState temporary;
    cuda_check(cudaGetDevice(&temporary.previous_device));
    cuda_check(cudaSetDevice(logical_device));
    const std::size_t offset_bytes = (static_cast<std::size_t>(n)+1)*sizeof(int);
    const std::size_t index_bytes = static_cast<std::size_t>(m)*sizeof(int);
    const auto values = weighted ? static_cast<std::size_t>(m) * sizeof(double) : 0;
    const std::uint64_t arrays = 2ULL * (offset_bytes + index_bytes + values);
    // Only this worker writes the two host output vectors. The runtime
    // stays on the caller, and does not access either vector until get().
    // A future from std::launch::async joins before target is destroyed
    // if CUDA reports an error first.
    auto allocate_columns = [&target, m, weighted, materialize_unit_weights, pipeline]() {
        const auto start = Clock::now();
        if (pipeline) target.incoming_sources.reserve(static_cast<std::size_t>(m));
        else target.incoming_sources.resize(static_cast<std::size_t>(m));
        if (weighted) target.incoming_weights.resize(static_cast<std::size_t>(m));
        else if (materialize_unit_weights)
            target.incoming_weights.assign(static_cast<std::size_t>(m), 1.0);
        return seconds(start, Clock::now());
    };
    std::future<double> columns;
    auto finish_columns = [&]() {
        if (!columns.valid()) return;
        measured.host_csc_allocation_seconds = columns.get();
        now = Clock::now();
        measured.host_csc_exposed_seconds += seconds(step, now);
        step = now;
    };
    auto decline = [&](const char* reason) {
        step = Clock::now();
        finish_columns();
        temporary.release();
        measured.declined = reason;
        measured.total_seconds = seconds(begin, Clock::now());
        if (metrics) *metrics = measured;
        return std::vector<PageRankHostPartition>{};
    };
    if (automatic) {
        // A stale error must not be mistaken for failure of this allocation.
        cuda_check(cudaPeekAtLastError());
        std::size_t available = 0, total = 0;
        cuda_check(cudaMemGetInfo(&available, &total));
        measured.scratch_allowance_bytes = auto_transpose_allowance(available, limit_bytes);
        if (arrays > measured.scratch_allowance_bytes) {
            if (parallel) validate();
            return decline("array_limit");
        }
    }
    if (parallel) {
        try {
            columns = std::async(std::launch::async, allocate_columns);
            measured.host_prepare_async = true;
        } catch (const std::system_error&) {
            // A constrained host can still fill the columns on this thread.
        }
        const auto start = Clock::now();
        measured.context_handle_stream_seconds = seconds(step, start);
        validate();
        step = Clock::now();
        measured.metadata_and_denominator_seconds += seconds(start, step);
    }
    if (!columns.valid()) {
        measured.host_csc_allocation_seconds = allocate_columns();
        measured.host_csc_exposed_seconds = measured.host_csc_allocation_seconds;
    }
    now = Clock::now();
    measured.context_handle_stream_seconds += std::max(0., seconds(step, now) -
        measured.host_csc_exposed_seconds);
    step = now;
    try {
        cuda_check(cudaStreamCreateWithFlags(&temporary.stream, cudaStreamNonBlocking));
        sparse_check(cusparseCreate(&temporary.handle));
        sparse_check(cusparseSetStream(temporary.handle, temporary.stream));
        sparse_check(cusparseGetVersion(temporary.handle, &measured.cusparse_version));
        now = Clock::now(); measured.context_handle_stream_seconds += seconds(step, now); step = now;
        auto* in_offsets = static_cast<int*>(temporary.allocate(offset_bytes));
        auto* in_indices = static_cast<int*>(temporary.allocate(index_bytes));
        auto* out_offsets = static_cast<int*>(temporary.allocate(offset_bytes));
        auto* out_indices = static_cast<int*>(temporary.allocate(index_bytes));
        auto* input = static_cast<double*>(temporary.allocate(values));
        auto* output = static_cast<double*>(temporary.allocate(values));
        now = Clock::now(); measured.device_array_allocation_seconds = seconds(step, now); step = now;
        if (weighted) cuda_check(cudaMemcpyAsync(input, source.outgoing_weights.data(), values,
                                                cudaMemcpyHostToDevice, temporary.stream));
        cuda_check(cudaMemcpyAsync(in_offsets, source.outgoing_offsets.data(), offset_bytes,
                                  cudaMemcpyHostToDevice, temporary.stream));
        cuda_check(cudaMemcpyAsync(in_indices, source.outgoing_destinations.data(), index_bytes,
                                  cudaMemcpyHostToDevice, temporary.stream));
        cuda_check(cudaStreamSynchronize(temporary.stream));
        measured.h2d_bytes = offset_bytes + index_bytes + values;
        now = Clock::now(); measured.h2d_wall_seconds = seconds(step, now); step = now;
        std::size_t workspace_bytes = 0;
        sparse_check(cusparseCsr2cscEx2_bufferSize(temporary.handle, n, n, m, input,
            in_offsets, in_indices, output, out_offsets, out_indices, type,
            action, CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1, &workspace_bytes));
        measured.workspace_bytes = workspace_bytes;
        if (automatic && workspace_bytes > measured.scratch_allowance_bytes - arrays)
            return decline("workspace_limit");
        void* workspace = temporary.allocate(workspace_bytes);
        measured.temporary_explicit_device_peak_bytes = arrays + workspace_bytes;
        now = Clock::now(); measured.workspace_plan_allocation_seconds = seconds(step, now); step = now;
        sparse_check(cusparseCsr2cscEx2(temporary.handle, n, n, m, input,
            in_offsets, in_indices, output, out_offsets, out_indices, type,
            action, CUSPARSE_INDEX_BASE_ZERO, CUSPARSE_CSR2CSC_ALG1, workspace));
        cuda_check(cudaStreamSynchronize(temporary.stream));
        now = Clock::now(); measured.conversion_synchronized_wall_seconds = seconds(step, now); step = now;
        finish_columns();
        if (weighted) cuda_check(cudaMemcpyAsync(target.incoming_weights.data(), output, values,
                                                cudaMemcpyDeviceToHost, temporary.stream));
        cuda_check(cudaMemcpyAsync(target.incoming_offsets.data(), out_offsets, offset_bytes,
                                  cudaMemcpyDeviceToHost, temporary.stream));
        if (pipeline) {
            IndexDownload staged(temporary.stream);
            constexpr std::size_t slot = (4U << 20) / sizeof(int);
            measured.transient_pinned_host_bytes =
                staged.copy(target.incoming_sources, out_indices, m, slot);
        } else {
            cuda_check(cudaMemcpyAsync(target.incoming_sources.data(), out_indices, index_bytes,
                                      cudaMemcpyDeviceToHost, temporary.stream));
        }
        cuda_check(cudaStreamSynchronize(temporary.stream));
        now = Clock::now(); measured.d2h_wall_seconds = seconds(step, now); step = now;
        measured.d2h_bytes = offset_bytes + index_bytes + values;
        // Scaling affects only the row totals computed in validate().
        // Both final host columns still match their device counterparts.
        if (digests && index_bytes >= (16U << 20)) {
            // The original CSR is no longer read. The longest digest
            // column uses at most index_bytes / 64 bytes of its buffer.
            if (digests->indices)
                digest_converted_pages(out_indices, target.incoming_sources.data(),
                    index_bytes, in_indices, index_bytes, temporary.stream,
                    digests->source, digests->metrics);
            if (weighted && digests->weights)
                digest_converted_pages(output, target.incoming_weights.data(),
                    values, in_indices, index_bytes, temporary.stream,
                    digests->weight, digests->metrics);
            measured.digest_seconds = seconds(step, Clock::now());
        }
    } catch (const ScratchExhausted&) {
        if (!automatic) throw;
        // Only the allocator's OOM can trigger a retry. Never absorb a
        // failed kernel, a malformed CSR or another runtime error.
        const auto status = cudaPeekAtLastError();
        if (status == cudaErrorMemoryAllocation) (void)cudaGetLastError();
        else cuda_check(status);
        return decline("allocation_failed");
    }
    step = Clock::now();
    temporary.release();
    now = Clock::now(); measured.device_release_seconds = seconds(step, now);
    measured.total_seconds = seconds(begin, now); measured.conversion_performed = true;
    if (metrics) *metrics = measured;
    return result;
}
std::vector<PageRankHostPartition> build_whole_contiguous_page_rank_cusparse(
    const std::vector<PageRankOutgoingPartition>& outgoing,
    std::uint64_t vertex_count, bool materialize_unit_weights, int logical_device,
    PageRankCuSparseTransposeMetrics* metrics) {
    return build_whole_contiguous_page_rank_cusparse_borrowed(
        page_rank_outgoing_views(outgoing), vertex_count, materialize_unit_weights, logical_device, metrics);
}

}}
