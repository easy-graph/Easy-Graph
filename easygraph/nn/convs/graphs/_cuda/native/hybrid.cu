#include "dual.cuh"

// Each stream owns disjoint output rows. Both run TC before the CSR update.
extern "C" int schedule(const Plan *a, Pair *q, const int *cuts, const float *x, float *y, int h,
                        cudaStream_t main) {
  CHECK(cudaEventRecord(q->ready, main));
  CHECK(cudaStreamWaitEvent(q->side, q->ready, 0));
  for (int stage = 0; stage < 2; ++stage)
    for (int j = 0; j < 2; ++j) {
      const int *lo = cuts + 3 * j;
      CHECK(launch(*a, lo, lo + 3, stage == 0, false, x, y, h, j ? q->side : main));
    }
  CHECK(cudaEventRecord(q->done, q->side));
  CHECK(cudaStreamWaitEvent(main, q->done, 0));
  return 0;
}
template <int F, bool HALF, bool FULL>
__global__ void probe(int panels, int tiles, const U *A, const int *C, const float *x, float *y) {
  const int w = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4,
            t = lane % 4;
  if (w >= panels)
    return;
  int lo = w * tiles, hi = lo + tiles;
  constexpr int K = HALF ? 1 : F / 8;
  float v[K][4] = {};
  if constexpr (FULL) {
    if constexpr (HALF)
      small(8 * w, lo, hi, 0, F, A, C, x, v[0]);
    else
      dense<F>(16 * w, lo, hi, 0, F, A, C, x, v);
  } else {
// Each loaded value reaches a global store. Four independent accumulators.
#pragma unroll 4
    for (int k = lo; k < hi; ++k) {
      int i = C[4 * k + t];
#pragma unroll
      for (int f = 0; f < F / 8; f++) {
        float a = x[i * F + g + 8 * f];
        if constexpr (HALF)
          v[0][2 * ((k - lo) & 1) + f] += a;
        else
          v[f][(k - lo) & 3] += a;
      }
    }
  }
#pragma unroll
  for (int f = 0; f < K; f++)
    for (int c = 0; c < 4; c++)
      y[(w * K + f) * 128 + 32 * c + lane] = v[f][c];
}
__global__ void nop() {}
extern "C" int measure(agg_t agg, L *p, L *c, float *v, L *order, int n, U *A, int *C, float *x,
                       float *y, int panels, double *out) {
  cudaEvent_t a, b;
  CHECK(cudaEventCreate(&a));
  CHECK(cudaEventCreate(&b));
  for (int r = -2; r < 9; r++) {
    for (int j = 0; j < 18; j++) {
      int i = r % 2 ? 17 - j : j;
      int reps = i == 0 ? 64 : 4;
      CHECK(cudaEventRecord(a));
      for (int it = 0; it < reps; it++) {
        if (i == 0)
          nop<<<1, 32>>>();
        else if (i == 1) {
          CHECK(agg(p, c, v, x, y, order, n, nullptr, 0, 64, nullptr));
        } else {
          int id = (i - 2) / 4, tiles = (((i - 2) >> 1) & 1) ? 64 : 16;
          bool full = (i - 2) & 1;
#define RUN(F, H)                                                                                  \
  if (full) {                                                                                      \
    probe<F, H, true><<<panels / 4, 128>>>(panels, tiles, A, C, x, y);                             \
  } else {                                                                                         \
    probe<F, H, false><<<panels / 4, 128>>>(panels, tiles, A, C, x, y);                            \
  }
          if (id == 0) {
            RUN(8, false)
          } else if (id == 1) {
            RUN(16, false)
          } else if (id == 2) {
            RUN(32, false)
          } else {
            RUN(16, true)
          }
        }
      }
      CHECK(cudaEventRecord(b));
      CHECK(cudaEventSynchronize(b));
      float ms;
      CHECK(cudaEventElapsedTime(&ms, a, b));
      if (r >= 0)
        out[18 * r + i] = ms * 1e6 / reps;
    }
  }
  CHECK(cudaEventDestroy(a));
  CHECK(cudaEventDestroy(b));
  return cudaGetLastError();
}
