// Exact nonnegative parallel-delta SSSP, with device-resident control.
// All graph, output and workspace pointers are borrowed from the session Arena.
#include "device_delta_shared.cuh"

using gpu_easygraph::BLOCK;
using gpu_easygraph::blocks_for;
using gpu_easygraph::DeltaControl;
using gpu_easygraph::DeltaWorkspace;
using gpu_easygraph::IEEE_INF;

namespace {
__global__ void finalize_min(const double* partial, int count, DeltaControl* ctl) {
    if (ctl->done) return;
    double value = IEEE_INF;
    for (int i = threadIdx.x; i < count; i += BLOCK)
        value = fmin(value, partial[i]);
    value = gpu_easygraph::block_min(value);
    if (threadIdx.x == 0) {
        ctl->delta = value;
        ctl->active = 0;
        ++ctl->rounds;
        if (value >= IEEE_INF) ctl->done = 1;
    }
}
}

// Older v3 libraries have the same launch ABI but use signed int cursors.
extern "C" int eggpu_device_delta_ieee_v3_cursor_bits() {
    return 64;
}

extern "C" int eggpu_device_delta_ieee_v3(const int* row, const int* col, const double* weight,
    const int* sources, int n, int m, int source_count, int width, int checkpoint, int launch_cap,
    void* workspace, std::size_t workspace_capacity, double* output, cudaStream_t stream,
    std::uint64_t* d2h_bytes, int* rounds, int* queued_rounds, int* checkpoints) {
    *d2h_bytes = 0;
    *rounds = *queued_rounds = *checkpoints = 0;
    if (n < 0 || m < 0 || source_count < 0 || width < 1 || width > 32 ||
        (width & (width - 1)) || checkpoint < 1 || launch_cap < 1)
        return int(cudaErrorInvalidValue);
    if (!n || !source_count) return int(cudaSuccess);
    const std::size_t need = DeltaWorkspace::required_bytes(n, source_count);
    if (!need || !row || !sources || !workspace || !output || (m && (!col || !weight)) ||
        workspace_capacity < need || std::uintptr_t(workspace) % 256)
        return int(cudaErrorInvalidValue);
    const DeltaWorkspace work(workspace, n);
    const int scan = blocks_for(n);
    const int reduction = blocks_for(n, 4096);
    const int expand = blocks_for(std::int64_t(n) * width, launch_cap);
    // Each live round settles at least one vertex, including the initial source.
    // Trim only the extra queued round if it would overflow the int ABI counter.
    const auto limit = std::min<std::int64_t>(std::int64_t(n) + 1, INT32_MAX / source_count);
    cudaError_t error;
#define CHECK(expr) do { error = (expr); if (error != cudaSuccess) return int(error); } while (0)
    gpu_easygraph::d_calc_min_edge<true><<<scan, BLOCK, 0, stream>>>(row, weight, n, work.edge_min);
    CHECK(cudaGetLastError());
    for (int source = 0; source < source_count; ++source) {
        double* distance = output + std::size_t(source) * n;
        gpu_easygraph::d_sssp_delta_init<true><<<scan, BLOCK, 0, stream>>>(
            n, sources, source, distance, work.unsettled, work.frontier, work.control);
        CHECK(cudaGetLastError());
        DeltaControl host;
        for (std::int64_t first = 0; first < limit; first += checkpoint) {
            const int batch = int(std::min<std::int64_t>(checkpoint, limit - first));
            for (int iteration = 0; iteration < batch; ++iteration) {
                gpu_easygraph::d_sssp_delta_relax<true><<<expand, BLOCK, 0, stream>>>(
                    row, col, weight, work.frontier, distance, work.control, width);
                gpu_easygraph::d_sssp_delta_reduce_partial<true><<<reduction, BLOCK, 0, stream>>>(
                    distance, work.unsettled, work.edge_min, work.partial, n, work.control);
                finalize_min<<<1, BLOCK, 0, stream>>>(work.partial, reduction, work.control);
                gpu_easygraph::d_sssp_delta_build_frontier<true><<<scan, BLOCK, 0, stream>>>(
                    distance, work.unsettled, work.frontier, n, work.control, 0.);
            }
            CHECK(cudaGetLastError());
            *queued_rounds += batch;
            CHECK(cudaMemcpyAsync(&host, work.control, sizeof(host), cudaMemcpyDeviceToHost, stream));
            CHECK(cudaStreamSynchronize(stream));
            *d2h_bytes += sizeof(host);
            ++*checkpoints;
            if (host.done) break;
        }
        if (!host.done) return int(cudaErrorUnknown);
        *rounds += int(host.rounds);
    }
#undef CHECK
    return int(cudaSuccess);
}
