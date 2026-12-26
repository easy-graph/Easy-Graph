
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
                               int tasks, int width) {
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
      output[static_cast<int64_t>(row) * width + feature + c * 32] = sum[c];
}

extern "C" int aggregate(const int64_t *offsets, const int64_t *sources, const float *weights,
                         const float *input, float *output, const int64_t *regular,
                         int regular_count, const int64_t *hubs, int hub_count, int width,
                         void *stream) {
  if (regular_count) {
    const dim3 grid((regular_count + 7) / 8, (width + 63) / 64);
    aggregate_rows<false><<<grid, 256, 0, (cudaStream_t)stream>>>(
        offsets, sources, weights, input, output, regular, regular_count, width);
    const auto err = cudaGetLastError();
    if (err != cudaSuccess)
      return static_cast<int>(err);
  }
  if (hub_count) {
    const dim3 grid(hub_count, (width + 63) / 64);
    aggregate_rows<true><<<grid, 256, 0, (cudaStream_t)stream>>>(offsets, sources, weights, input,
                                                                 output, hubs, hub_count, width);
    return static_cast<int>(cudaGetLastError());
  }
  return 0;
}

#ifdef EASYGRAPH_FUSED

#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/cuda/CUDAGraphsUtils.cuh>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/Utils.h>
#include <mutex>
#include <string>
#include <algorithm>

static thread_local std::string last_error;

__device__ __forceinline__ float relu_value(float a) { return a < 0.0f ? 0.0f : a; }

// The stochastic element-to-Philox mapping matches the installed Torch 2.6
// native contiguous FP32 Dropout. Arithmetic and bias/ReLU are our fused work.
template <int V>
__global__ void fused_post_rng(const float *x, const float *bias, float *y, float *relu, bool *mask,
                               int64_t count, int width, float keep,
                               at::PhiloxCudaState random_state) {
  auto unpacked = at::cuda::philox::unpack(random_state);
  int64_t thread = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  int64_t span = (int64_t)gridDim.x * blockDim.x;
  curandStatePhilox4_32_10_t generator;
  curand_init(std::get<0>(unpacked), thread, std::get<1>(unpacked), &generator);
  float multiplier = 1.0f / keep;

  if constexpr (V == 4) {
    for (int64_t start = thread * V; start < count; start += span * V) {
      float4 numbers = curand_uniform4(&generator);
      float4 input = __ldg(reinterpret_cast<const float4 *>(x + start));
      float4 relu_values, outputs;
      uchar4 mask_values;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float a = (&input.x)[j];
        if (bias)
          a = __fadd_rn(a, bias[(start + j) % width]);
        float r = relu_value(a);
        bool active = (&numbers.x)[j] < keep;
        (&relu_values.x)[j] = r;
        (&mask_values.x)[j] = (unsigned char)active;
        (&outputs.x)[j] = __fmul_rn(__fmul_rn(r, (float)active), multiplier);
      }
      // Same four FP32 values and four byte masks, one vector transfer
      // each. No state compression or change of RNG element mapping.
      *reinterpret_cast<float4 *>(relu + start) = relu_values;
      *reinterpret_cast<uchar4 *>(mask + start) = mask_values;
      *reinterpret_cast<float4 *>(y + start) = outputs;
    }
  } else if constexpr (V > 1) {
    for (int64_t start = thread * V; start < count; start += span * V) {
      float4 numbers = curand_uniform4(&generator);
#pragma unroll
      for (int j = 0; j < V; ++j) {
        int64_t pos = start + j;
        float a = x[pos];
        if (bias)
          a = __fadd_rn(a, bias[pos % width]);
        float r = relu_value(a);
        bool active = (&numbers.x)[j] < keep;
        relu[pos] = r;
        mask[pos] = active;
        y[pos] = __fmul_rn(__fmul_rn(r, (float)active), multiplier);
      }
    }
  } else {
    int64_t rounds = (count + span * 4 - 1) / (span * 4);
    for (int64_t round = 0; round < rounds; ++round) {
      float4 numbers = curand_uniform4(&generator);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int64_t pos = thread + round * span * 4 + span * j;
        if (pos < count) {
          float a = x[pos];
          if (bias)
            a = __fadd_rn(a, bias[pos % width]);
          float r = relu_value(a);
          bool active = (&numbers.x)[j] < keep;
          relu[pos] = r;
          mask[pos] = active;
          y[pos] = __fmul_rn(__fmul_rn(r, (float)active), multiplier);
        }
      }
    }
  }
}

__global__ void fused_post_plain(const float *x, const float *bias, float *y, int64_t count,
                                 int width) {
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += (int64_t)blockDim.x * gridDim.x) {
    float v = x[i];
    if (bias)
      v = __fadd_rn(v, bias[i % width]);
    y[i] = relu_value(v);
  }
}

__global__ void fused_post_grad(const float *dy, const float *relu, const bool *mask, float *dx,
                                int64_t count, float multiplier) {
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += (int64_t)blockDim.x * gridDim.x) {
    float g = dy[i];
    if (mask)
      g = __fmul_rn(__fmul_rn((float)mask[i], g), multiplier);
    dx[i] = relu[i] <= 0.0f ? 0.0f : g;
  }
}

extern "C" int epilogue_forward(const float *x, const float *b, float *y, float *r, bool *mask,
                                int64_t n, int width, double probability, void *opaque_stream) {
  try {
    if (!n)
      return 0;
    auto stream = (cudaStream_t)opaque_stream;
    const auto *props = at::cuda::getCurrentDeviceProperties();
    int grid = std::min<int64_t>((n + 255) / 256, props->multiProcessorCount *
                                                      (props->maxThreadsPerMultiProcessor / 256));
    if (probability > 0.0) {
      auto gen = at::get_generator_or_default<at::CUDAGeneratorImpl>(
          std::nullopt, at::cuda::detail::getDefaultCUDAGenerator());
      at::PhiloxCudaState state;
      // Each vector iteration consumes a full uniform4, including float2 tails.
      const int span = n % 4 == 2 ? 2 : 4;
      uint64_t increment = ((n - 1) / ((int64_t)256 * grid * span) + 1) * 4;
      {
        std::lock_guard<std::mutex> guard(gen->mutex_);
        state = gen->philox_cuda_state(increment);
      }
      float keep = (float)(1.0 - probability);
      if (n % 4 == 0)
        fused_post_rng<4><<<grid, 256, 0, stream>>>(x, b, y, r, mask, n, width, keep, state);
      else if (n % 2 == 0)
        fused_post_rng<2><<<grid, 256, 0, stream>>>(x, b, y, r, mask, n, width, keep, state);
      else
        fused_post_rng<1><<<grid, 256, 0, stream>>>(x, b, y, r, mask, n, width, keep, state);
    } else
      fused_post_plain<<<grid, 256, 0, stream>>>(x, b, y, n, width);
    return (int)cudaGetLastError();
  } catch (const std::exception &e) {
    last_error = e.what();
    return -1;
  }
}
extern "C" int epilogue_backward(const float *dy, const float *r, const bool *mask, float *dx,
                                 int64_t n, double probability, void *opaque_stream) {
  if (!n)
    return 0;
  int grid = (int)std::min<int64_t>((n + 255) / 256, 4096);
  float scale = (float)(1.0 / (1.0 - probability));
  fused_post_grad<<<grid, 256, 0, (cudaStream_t)opaque_stream>>>(dy, r, mask, dx, n, scale);
  return (int)cudaGetLastError();
}
extern "C" const char *epilogue_error(int e) {
  return e < 0 ? last_error.c_str() : cudaGetErrorString((cudaError_t)e);
}

#endif
