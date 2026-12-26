#include "reverse.cuh"
#undef GO
using L = int64_t;
using U = unsigned;
__device__ __forceinline__ void small(int row, int lo, int hi, int f, int h, const U *A,
                                      const int *C, const float *x, float *z) {
  int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
  if (lo == hi)
    return;
  float dr = rowfactor(A, row + g);
  for (int k = lo; k < hi; k++) {
    int i = C[4 * k + t], j = f + g;
    U a = i >= 0 && j < h ? tf(x[(L)i * h + j]) : 0,
      b = i >= 0 && j + 8 < h ? tf(x[(L)i * h + j + 8]) : 0, u = weight(pair_at(A, k, t), dr, g);
    asm volatile("mma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32 "
                 "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                 : "+f"(z[0]), "+f"(z[1]), "+f"(z[2]), "+f"(z[3])
                 : "r"(a), "r"(b), "r"(u));
  }
}
// Transpose an 8x8 accumulator fragment. Two shuffle permutations per lane.
__device__ __forceinline__ void addpair(float a, float b, float &x, float &y) {
  int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
  float v = __shfl_sync(~0u, (g & 1) ? b : a, 8 * t + 4 * (g & 1) + g / 2);
  float w = __shfl_sync(~0u, (g & 1) ? a : b, 8 * t + 4 * ((g & 1) ^ 1) + g / 2);
  x += (g & 1) ? w : v;
  y += (g & 1) ? v : w;
}
template <int M, bool PRIOR>
__global__ void mapped(const int *desc, int n, const U *A, const int *C, const U *B, const int *D,
                       const L *p, const L *col, const float *val, const float *x, float *y,
                       int h) {
  int task = blockIdx.x * 4 + threadIdx.x / 32, nt = (h + 15) / 16, idx = task / nt,
      i = M == 1 ? idx / 2 : idx;
  if (i >= n)
    return;
  const int *d = desc + 10 * i;
  int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4, f = task % nt * 16, lo = d[0], hi = d[1],
      bits = PRIOR ? d[7] : 0;
  if constexpr (M == 1) {
    int r = idx % 2;
    float z[4] = {};
    small(lo + 8 * r, d[4 + r], d[5 + r], f, h, B, D, x, z);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      int row = lo + 8 * r + 2 * t + j % 2, k = f + g + 8 * (j / 2);
      if (row < hi && k < h) {
        L o = (L)row * h + k;
        y[o] = z[j] + ((bits >> (row - lo)) & 1 ? y[o] : 0.f);
      }
    }
  } else {
    float z[2][4] = {};
    dense<16>(lo, d[2], d[3], f, h, A, C, x, z);
#pragma unroll
    for (int r = 0; r < 2; r++) {
      if (d[4 + r] < d[5 + r]) {
        float u[4] = {};
        small(lo + 8 * r, d[4 + r], d[5 + r], f, h, B, D, x, u);
        addpair(u[0], u[1], z[0][2 * r], z[0][2 * r + 1]);
        addpair(u[2], u[3], z[1][2 * r], z[1][2 * r + 1]);
      }
      int row = lo + 8 * r + g;
      if (row >= hi)
        continue;
      bool fused = M == 3 && ((d[8] >> (row - lo)) & 1);
      if (fused) {
        for (L e = p[row]; e < p[row + 1]; e++) {
          int src = col[e];
          float v = val[e];
#pragma unroll
          for (int j = 0; j < 4; j++) {
            int k = f + 8 * (j / 2) + 2 * t + j % 2;
            if (k < h)
              z[j / 2][2 * r + j % 2] = fmaf(v, x[(L)src * h + k], z[j / 2][2 * r + j % 2]);
          }
        }
      }
#pragma unroll
      for (int j = 0; j < 4; j++) {
        int k = f + 8 * (j / 2) + 2 * t + j % 2;
        if (k < h) {
          L o = (L)row * h + k;
          y[o] = z[j / 2][2 * r + j % 2] + (!fused && ((bits >> (row - lo)) & 1) ? y[o] : 0.f);
        }
      }
    }
  }
}
extern "C" int applymap(int m, int prior, agg_t agg, const L *p, const L *c, const float *v,
                        const L *reg, int nr, const L *hub, int nh, const int *d, int n, const U *A,
                        const int *C, const U *B, const int *D, const unsigned char *has,
                        const float *x, float *y, int h, cudaStream_t s) {
  if (prior) {
    int rc = agg(p, c, v, x, y, reg, nr, hub, nh, h, s);
    if (rc)
      return rc;
  }
  int grid = (n * ((h + 15) / 16) * (m == 1 ? 2 : 1) + 3) / 4;
#define GO(M, P) mapped<M, P><<<grid, 128, 0, s>>>(d, n, A, C, B, D, p, c, v, x, y, h)
  if (prior) {
    if (m == 1) {
      GO(1, true);
    } else if (m == 2) {
      GO(2, true);
    } else {
      GO(3, true);
    }
  } else {
    if (m == 1) {
      GO(1, false);
    } else if (m == 2) {
      GO(2, false);
    } else {
      GO(3, false);
    }
    if (nr)
      aggregate_rows<false>
          <<<dim3((nr + 7) / 8, (h + 63) / 64), 256, 0, s>>>(p, c, v, x, y, reg, nr, h, has);
    if (nh)
      aggregate_rows<true><<<dim3(nh, (h + 63) / 64), 256, 0, s>>>(p, c, v, x, y, hub, nh, h, has);
  }
  return cudaGetLastError();
}
