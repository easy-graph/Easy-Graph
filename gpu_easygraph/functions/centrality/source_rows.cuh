#pragma once

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

#include "../../../easygraph/gpu/_brandes.cuh"
#include "buffer_cache.h"
#include "common.h"
#include "device_graph_cache.h"
#include "weighted_rows.cuh"

namespace gpu_easygraph {
namespace local_paths {

// Keep the public single-device and source-sharded interfaces on the same
// traversal, reduction, allocation and error paths. No device pointer can
// survive switching to another device through a thread-local buffer.
struct Timer {
  cudaEvent_t start = nullptr, stop = nullptr;
  ~Timer() {
    if (start)
      cudaEventDestroy(start);
    if (stop)
      cudaEventDestroy(stop);
  }
};

static inline bool use_unit_traversal(bool bc, const double *costs, bool unit) {
  if (!unit)
    return false;
  if (!costs)
    return true; // topology-only artifact
  const char *mode = std::getenv(bc ? "EASYGRAPH_GPU_BC_UNWEIGHTED_BFS"
                                    : "EASYGRAPH_GPU_CLOSENESS_UNWEIGHTED_BFS");
  if (!mode)
    return true;
  for (auto v : {"1", "ON", "on", "AUTO", "auto", "TRUE", "true", "YES", "yes"})
    if (std::strcmp(mode, v) == 0)
      return true;
  return false;
}

// One thread block consumes as many sources as necessary, claiming the
// next source at completion. Kernels for unweighted inputs never load W.
template <bool bc, bool unit>
static __global__ void __launch_bounds__(1024)
    source_rows(const int *ptr, const int *col, const double *costs,
                const int *ids, int n, int count, int tile, int endpoints,
                unsigned *counter, double *result, double *distances_out,
                double *sigma, int *work) {
  __shared__ unsigned index;
  __shared__ int sizes[3], flags[3];
  const long long offset = (long long)blockIdx.x * n;
  const long long width = bc ? n : (n + 31LL) / 32;
  const long long words = unit ? width + n : 3LL * n;
  int *row = work + blockIdx.x * words;
  for (;;) {
    if (!threadIdx.x)
      index = atomicAdd(counter, 1u);
    __syncthreads();
    if (index >= (unsigned)count)
      return;
    const int source = ids[index];
    if (unit) {
      frontier_source(ptr, col, source, row, width, row + width,
                      bc ? sigma + offset : nullptr, result,
                      bc ? nullptr : result + index, n, bc, endpoints);
    } else {
      double *distance = distances_out + offset;
      distances(ptr, col, costs, n, source, distance, row, tile);
      if (bc) {
        dependency_row<false, false, true>(
            Block(), threadIdx.x, blockDim.x, !threadIdx.x, source, n, ptr, col,
            costs, distance, row, row + n, row + 2LL * n, sizes, flags,
            sigma + offset, result, endpoints, 0);
      } else {
        closeness(distance, n, result + index);
      }
    }
    __syncthreads();
  }
}

static __global__ void rescale(int n, double scale, double *result) {
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += (long long)blockDim.x * gridDim.x)
    result[i] *= scale;
}

static inline int allocate(const DeviceCsrView &view, int &blocks,
                           std::size_t fixed, std::size_t row, double fraction,
                           PersistentDeviceBuffer &ephemeral, void **data) {
  // Fit rows to available memory on growth. Halving after an allocation
  // failure also handles a changing live workload or fragmentation.
  const std::size_t limit = 144u << 20;
  while (blocks) {
    const std::size_t bytes = fixed + row * blocks;
    int code = borrow_csr_scratch(view, bytes, data, limit, fraction);
    if (code == EG_GPU_SUCC && !*data) {
      code = ephemeral.ensure_bytes(bytes);
      if (code == EG_GPU_SUCC)
        *data = ephemeral.data();
    }
    if (code != EG_GPU_FAILED_TO_ALLOCATE_DEVICE_MEM || blocks == 1)
      return code;
    (void)cudaGetLastError();
    blocks /= 2;
  }
  return EG_GPU_FAILED_TO_ALLOCATE_DEVICE_MEM;
}

template <bool bc, bool unit>
static int submit(const DeviceCsrView &view, const int *sources, int n,
                  int arcs, int jobs, int tile, int endpoints, double scale,
                  double *output, double *seconds) {
  const std::size_t vertices = n;
  const std::size_t length = bc ? n : jobs;
  const std::size_t fixed = (length + 1) * sizeof(double) + sizeof(int) * jobs;
  const std::size_t ints =
      unit ? vertices + (bc ? vertices : (vertices + 31) / 32) : 3 * vertices;
  const std::size_t doubles = ((bc ? 1 : 0) + (unit ? 0 : 1)) * vertices;
  const std::size_t row = ints * sizeof(int) + doubles * sizeof(double);
  int blocks = std::min<std::size_t>(
      {std::size_t(jobs), 512u, std::max<std::size_t>(1, (128u << 20) / row)});
  double fraction = 0.45;
  if (bc) {
    if (const char *v =
            std::getenv("EASYGRAPH_GPU_BC_MAX_CONCURRENT_SOURCES")) {
      long cap = std::strtol(v, nullptr, 10);
      if (cap > 0 && cap < blocks)
        blocks = static_cast<int>(cap);
    }
    if (const char *v = std::getenv("EASYGRAPH_GPU_BC_WORKSPACE_FRACTION")) {
      const double rate = std::strtod(v, nullptr);
      if (rate > 0. && rate < 0.95)
        fraction = rate;
    }
  }
  int threads =
      (n < 4096 || (arcs < 4LL * n && n < 16384))
          ? 256
          : (n >= 65536 || (bc && n >= 8192 && jobs <= 256) ? 1024 : 512);
  if (!bc && n >= 1024 && jobs <= 128 && arcs >= 4LL * n)
    threads = 1024;
  if (!unit && n >= 2048 && jobs <= 128 && arcs >= 4LL * n)
    threads = 1024;
  PersistentDeviceBuffer ephemeral;
  void *data = nullptr;
  int status = allocate(view, blocks, fixed, row, fraction, ephemeral, &data);
  if (status != EG_GPU_SUCC)
    return status;
  auto *counter = static_cast<unsigned *>(data);
  auto *result = static_cast<double *>(data) + 1;
  auto *dist = result + length;
  auto *sigma = dist + (unit ? 0 : blocks * vertices);
  auto *work = reinterpret_cast<int *>(dist + blocks * doubles);
  auto *ids = work + blocks * ints;

  const std::size_t clear =
      bc ? sizeof(double) * (1 + length) : sizeof(unsigned);
  if (cudaMemset(data, 0, clear) != cudaSuccess)
    return EG_GPU_DEVICE_ERR;
  thread_local PersistentPinnedBuffer staging;
  bool registered = false;
  const int *host_ids = prepare_h2d_source(sources, jobs, staging, &registered);
  const auto copied =
      cudaMemcpy(ids, host_ids, sizeof(int) * jobs, cudaMemcpyHostToDevice);
  release_h2d_source(host_ids, registered);
  if (copied != cudaSuccess)
    return EG_GPU_DEVICE_ERR;
  Timer timer;
  if (seconds && (cudaEventCreate(&timer.start) != cudaSuccess ||
                  cudaEventCreate(&timer.stop) != cudaSuccess ||
                  cudaEventRecord(timer.start) != cudaSuccess))
    return EG_GPU_DEVICE_ERR;
  source_rows<bc, unit><<<blocks, threads>>>(view.d_V, view.d_E, view.d_W, ids,
                                             n, jobs, tile, endpoints, counter,
                                             result, dist, sigma, work);
  if (cudaGetLastError() != cudaSuccess)
    return EG_GPU_DEVICE_ERR;
  if (bc && scale != 1.) {
    rescale<<<std::min(512, 1 + (n - 1) / 256), 256>>>(n, scale, result);
    if (cudaGetLastError() != cudaSuccess)
      return EG_GPU_DEVICE_ERR;
  }
  if (seconds && cudaEventRecord(timer.stop) != cudaSuccess)
    return EG_GPU_DEVICE_ERR;
  if (cudaMemcpy(output, result, sizeof(double) * length,
                 cudaMemcpyDeviceToHost) != cudaSuccess)
    return EG_GPU_DEVICE_ERR;
  if (seconds) {
    float elapsed = 0.f;
    if (cudaEventElapsedTime(&elapsed, timer.start, timer.stop) != cudaSuccess)
      return EG_GPU_DEVICE_ERR;
    *seconds = 1.e-3 * elapsed;
  }
  return EG_GPU_SUCC;
}

template <bool bc>
static int run(const int *ptr, const int *col, const double *costs,
               const int *sources, int n, int arcs, int jobs, int tile,
               int endpoints, bool unweighted, double scale, double *output,
               double *seconds) {
  if (seconds)
    *seconds = 0.;
  if (n < 1 || jobs < 1) {
    if (bc && n > 0)
      std::fill_n(output, n, 0.);
    return EG_GPU_SUCC;
  }
  const bool unit = use_unit_traversal(bc, costs, unweighted);
  if (!unit && (tile < 1 || tile > 32 || (tile & (tile - 1))))
    return EG_GPU_DEVICE_ERR;
  DeviceCsrView view;
  const int status = acquire_device_csr(ptr, col, costs, n, arcs, !unit, &view);
  if (status != EG_GPU_SUCC)
    return status;
  return unit ? submit<bc, true>(view, sources, n, arcs, jobs, tile, endpoints,
                                 scale, output, seconds)
              : submit<bc, false>(view, sources, n, arcs, jobs, tile, endpoints,
                                  scale, output, seconds);
}

} // namespace local_paths
} // namespace gpu_easygraph
