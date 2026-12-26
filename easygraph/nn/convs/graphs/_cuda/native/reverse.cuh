#include "joint.cuh"

#include <cuda_runtime.h>
#include <cstdint>

// C2/P32: a warp produces 64 feature columns from groups of 32 edges.
// For a row with at least 1024 entries, the eight warps of one block
// instead compute separate edge ranges, then combine their partial sums.
template <bool LONG_ROW>
__global__ void aggregate_rows(const int64_t *__restrict__ offsets,
                               const int64_t *__restrict__ sources,
                               const float *__restrict__ weights, const float *__restrict__ input,
                               float *__restrict__ output, const int64_t *__restrict__ schedule,
                               int tasks, int width, const unsigned char *has) {
  constexpr int warps = 8;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int task = LONG_ROW ? blockIdx.x : blockIdx.x * warps + warp;
  if (task >= tasks)
    return;
  const int row = schedule[task];
  const int feature = blockIdx.y * 64 + lane;
  int begin = offsets[row], end = offsets[row + 1];
  if constexpr (LONG_ROW) {
    const int chunk = ((end - begin + warps * 32 - 1) / (warps * 32)) * 32;
    begin = min(end, begin + warp * chunk);
    end = min(end, begin + chunk);
  }
  __shared__ int source_offsets[warps][32];
  __shared__ float edge_weights[warps][32];
  float sum[2] = {};
  float prior[2] = {};
  if ((!LONG_ROW || warp == 0) && has[row]) {
#pragma unroll
    for (int c = 0; c < 2; c++)
      if (feature + 32 * c < width)
        prior[c] = output[(int64_t)row * width + feature + 32 * c];
  }
  for (int edge = begin; edge < end; edge += 32) {
    int source = -1;
    float weight = 0;
    if (edge + lane < end) {
      source = static_cast<int>(__ldg(sources + edge + lane)) * width;
      weight = __ldg(weights + edge + lane);
    }
    source_offsets[warp][lane] = source;
    edge_weights[warp][lane] = weight;
    __syncwarp();
    // All lanes traverse exactly the valid edges. Prefetch eight independent sources at once.
    int count = min(32, end - edge), j = 0;
#pragma unroll 1
    for (; j + 8 <= count; j += 8) {
      float x0[8], x1[8], wt[8];
#pragma unroll
      for (int a = 0; a < 8; a++) {
        const int base = source_offsets[warp][j + a];
        wt[a] = edge_weights[warp][j + a];
        x0[a] = feature < width ? __ldg(input + base + feature) : 0.f;
        x1[a] = feature + 32 < width ? __ldg(input + base + feature + 32) : 0.f;
      }
#pragma unroll
      for (int a = 0; a < 8; a++) {
        sum[0] = fmaf(wt[a], x0[a], sum[0]);
        sum[1] = fmaf(wt[a], x1[a], sum[1]);
      }
    }
#pragma unroll 1
    for (; j < count; j++) {
      int base = source_offsets[warp][j];
      float w = edge_weights[warp][j];
      if (feature < width)
        sum[0] = fmaf(w, __ldg(input + base + feature), sum[0]);
      if (feature + 32 < width)
        sum[1] = fmaf(w, __ldg(input + base + feature + 32), sum[1]);
    }
    __syncwarp();
  }
  if constexpr (LONG_ROW) {
    __shared__ float partial[warps][2][32];
#pragma unroll
    for (int c = 0; c < 2; ++c)
      partial[warp][c][lane] = sum[c];
    __syncthreads();
    if (warp != 0)
      return;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      sum[c] = partial[0][c][lane];
#pragma unroll
      for (int w = 1; w < warps; ++w)
        sum[c] += partial[w][c][lane];
    }
  }
#pragma unroll
  for (int c = 0; c < 2; ++c)
    if (feature + c * 32 < width)
      output[static_cast<int64_t>(row) * width + feature + c * 32] = sum[c] + prior[c];
}

extern "C" int rev(const int64_t *rp, const int64_t *ci, const float *val, const int64_t *reg,
                   int nr, const int64_t *hub, int nh, const int *rows, const int *p,
                   const unsigned *A, const int *cols, const int *mask, int end,
                   const unsigned char *has, const float *x, float *y, int h, cudaStream_t s) {
  int start = 0;
#define FIRST(F)                                                                                   \
  finish<F><<<((end - start) * ((h + F - 1) / F) + 3) / 4, 128, 0, s>>>(rows, p, A, cols, mask, x, \
                                                                        y, h, start, end)
  if (h <= 8) {
    FIRST(8);
  } else if (h <= 16) {
    FIRST(16);
  } else {
    FIRST(32);
  }
  if (nr)
    aggregate_rows<false>
        <<<dim3((nr + 7) / 8, (h + 63) / 64), 256, 0, s>>>(rp, ci, val, x, y, reg, nr, h, has);
  if (nh)
    aggregate_rows<true>
        <<<dim3(nh, (h + 63) / 64), 256, 0, s>>>(rp, ci, val, x, y, hub, nh, h, has);
  return cudaGetLastError();
}
