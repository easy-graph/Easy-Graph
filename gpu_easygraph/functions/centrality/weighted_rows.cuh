#pragma once

#include <cuda_runtime.h>

namespace gpu_easygraph {
namespace local_paths {

// One CTA repeatedly processes vertices whose distance decreased.  Keep
// two queues, a per-vertex enqueue round, and a monotonically decreasing
// FP64 label.  All weights have been validated as finite and positive, so
// ordering the unsigned representations gives the exact same minimum.
// A vertex that changes more than once is emitted only once per round.
// Even if its current relaxation raced with the improvement it will be
// processed again in the next round.
static __device__ __forceinline__ void distances(const int *ptr, const int *col,
                                                 const double *costs, int n,
                                                 int source, double *values,
                                                 int *work, int lanes) {
  const int lane = threadIdx.x;
  int *now = work;
  int *next = work + n;
  int *epoch = work + 2LL * n;
  __shared__ int size[2];
  for (long long i = lane; i < n; i += blockDim.x) {
    epoch[i] = -1;
    values[i] = i == source ? 0. : __longlong_as_double(0x7ff0000000000000LL);
  }
  if (!lane) {
    size[0] = 1;
    size[1] = 0;
    now[0] = source;
  }
  __syncthreads();
  auto *bits = reinterpret_cast<unsigned long long *>(values);
  for (int step = 0;; ++step) {
    const int length = size[step & 1];
    if (!length)
      break;
    const int width = length <= blockDim.x / 16 ? 32 : lanes;
    int *tail = size + ((step + 1) & 1);
    for (long long i = lane / width; i < length; i += blockDim.x / width) {
      int v = now[i];
      // A concurrent predecessor can improve this vertex. Use a
      // read-modify-write to avoid torn or non-atomic FP64 loads.
      unsigned mask = (0xffffffffu >> (32 - width))
                      << ((lane & 31) - (lane % width));
      double dv = 0.;
      if (lane % width == 0)
        dv = __longlong_as_double(atomicCAS(bits + v, 0ULL, 0ULL));
      dv = __shfl_sync(mask, dv, 0, width);
      for (long long j = (long long)ptr[v] + lane % width; j < ptr[v + 1];
           j += width) {
        const int w = col[j];
        const unsigned long long proposal = __double_as_longlong(dv + costs[j]);
        if (atomicMin(bits + w, proposal) > proposal &&
            atomicExch(epoch + w, step) != step) {
          unsigned ready = __activemask();
          int owner = __ffs(ready) - 1;
          int me = lane & 31;
          int pos = (me == owner ? atomicAdd(tail, __popc(ready)) : 0);
          pos =
              __shfl_sync(ready, pos, owner) + __popc(ready & ((1u << me) - 1));
          next[pos] = w;
        }
      }
    }
    __syncthreads();
    // Every thread has consumed the old counter. The following
    // barrier is also necessary before that counter becomes a tail.
    if (!lane)
      size[step & 1] = 0;
    __syncthreads();
    int *swap = now;
    now = next;
    next = swap;
  }
  __syncthreads();
}

static __device__ __forceinline__ void closeness(const double *values, int n,
                                                 double *score) {
  const int id = threadIdx.x, lane = id & 31;
  __shared__ double2 totals[32];
  int reached = 0;
  double sum = 0.;
  for (long long i = id; i < n; i += blockDim.x) {
    const double x = values[i];
    if (x > 0. && isfinite(x)) {
      sum += x;
      ++reached;
    }
  }
  for (int step = 16; step; step >>= 1) {
    reached += __shfl_down_sync(0xffffffffu, reached, step);
    sum += __shfl_down_sync(0xffffffffu, sum, step);
  }
  if (!lane)
    totals[id >> 5] = make_double2(reached, sum);
  __syncthreads();
  if (!id) {
    for (int warp = 1; warp < blockDim.x / 32; ++warp) {
      reached += static_cast<int>(totals[warp].x);
      sum += totals[warp].y;
    }
    *score = sum ? (double)reached * reached / ((n - 1.) * sum) : 0.;
  }
  __syncthreads();
}

struct Block {
  __device__ __forceinline__ void sync() const { __syncthreads(); }
};

} // namespace local_paths
} // namespace gpu_easygraph
