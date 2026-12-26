#include <cuda_runtime.h>
#include <stdint.h>
__device__ unsigned tf(float x) {
  unsigned y;
  asm("cvt.rna.tf32.f32 %0,%1;" : "=r"(y) : "f"(x));
  return y;
}

// Row factors are warp-invariant across all source tiles of this panel.
__device__ __forceinline__ float rowfactor(const unsigned *A, int row) {
  return __uint_as_float(A[A[0] + row]);
}
__device__ __forceinline__ unsigned weight(uint2 code, float dr, int row) {
  unsigned bits = __float_as_uint(__fmul_rn(dr, __uint_as_float(code.x)));
  return ((code.y >> row) & 1u) ? ((bits + 4096u) & ~8191u) : 0u;
}
__device__ __forceinline__ uint2 pair_at(const unsigned *A, int k, int t) {
  return reinterpret_cast<const uint2 *>(A + 8)[4LL * k + t];
}
template <int F>
__device__ __forceinline__ void dense(int row, int lo, int hi, int f, int h, const unsigned *A,
                                      const int *cols, const float *x, float (&z)[F / 8][4]) {
  int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
  if (lo == hi)
    return;
  float dr0 = rowfactor(A, row + g), dr1 = rowfactor(A, row + g + 8);
  // Batch four independent gathers. Keep MMA order and handle the final 0-3 tiles separately.
  int k = lo;
  for (; k + 4 <= hi; k += 4) {
    int idx[4];
    unsigned u[4], v[4];
    float in[4][F / 8];
#pragma unroll
    for (int j = 0; j < 4; j++)
      idx[j] = cols[(k + j) * 4 + t];
#pragma unroll
    for (int j = 0; j < 4; j++) {
#pragma unroll
      for (int a = 0; a < F / 8; a++) {
        int col = f + 8 * a + g;
        in[j][a] = idx[j] >= 0 && col < h ? x[idx[j] * h + col] : 0.f;
      }
      uint2 w = pair_at(A, k + j, t);
      u[j] = weight(w, dr0, g);
      v[j] = weight(w, dr1, g + 8);
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
#pragma unroll
      for (int a = 0; a < F / 8; a++) {
        unsigned l = tf(in[j][a]);
        asm volatile("mma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32 "
                     "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                     : "+f"(z[a][0]), "+f"(z[a][1]), "+f"(z[a][2]), "+f"(z[a][3])
                     : "r"(u[j]), "r"(v[j]), "r"(l));
      }
    }
  }
  for (; k < hi; k++) {
    uint2 w = pair_at(A, k, t);
    unsigned u = weight(w, dr0, g), v = weight(w, dr1, g + 8);
    int i = cols[k * 4 + t];
#pragma unroll
    for (int a = 0; a < F / 8; a++) {
      int col = f + 8 * a + g;
      unsigned l = i >= 0 && col < h ? tf(x[i * h + col]) : 0;
      asm volatile("mma.sync.aligned.m16n8k4.row.col.f32.tf32.tf32.f32 "
                   "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
                   : "+f"(z[a][0]), "+f"(z[a][1]), "+f"(z[a][2]), "+f"(z[a][3])
                   : "r"(u), "r"(v), "r"(l));
    }
  }
}
// Only rows with CSR work own an earlier partial sum.
template <int F>
__global__ void finish(const int *rows, const int *p, const unsigned *A, const int *cols,
                       const int *mask, const float *x, float *y, int h, int start, int end) {
  int q = blockIdx.x * 4 + threadIdx.x / 32, nt = (h + F - 1) / F, b = start + q / nt;
  if (b >= end)
    return;
  int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4, f = q % nt * F;
  float z[F / 8][4] = {};
  dense<F>(rows[b * 2], p[b], p[b + 1], f, h, A, cols, x, z);
  int bits = mask[b];
#pragma unroll
  for (int a = 0; a < F / 8; a++)
    for (int c = 0; c < 4; c++) {
      int rr = g + (c / 2) * 8, i = rows[b * 2] + rr, j = f + a * 8 + 2 * t + c % 2;
      if (i < rows[b * 2 + 1] && j < h) {
        int o = i * h + j;
        y[o] = ((bits >> rr) & 1 ? y[o] : 0.f) + z[a][c];
      }
    }
}
// A dedicated warp computes TC partial sums. The others keep CSR results in registers.
template <int W>
__global__ void joint(const int *desc, const unsigned *A, const int *cols, const int64_t *rp,
                      const int64_t *ci, const float *val, const float *x, float *y, int h) {
  int b = blockIdx.x, l = threadIdx.x % 32, w = threadIdx.x / 32, f = blockIdx.y * 32;
  int row = desc[b * 4], end = desc[b * 4 + 1], lo = desc[b * 4 + 2], hi = desc[b * 4 + 3];
  __shared__ float tile[16][32];
  float s[16 / W] = {};
  if (w == W) {
    float z[4][4] = {};
    dense<32>(row, lo, hi, f, h, A, cols, x, z);
#pragma unroll
    for (int a = 0; a < 4; a++)
      for (int c = 0; c < 4; c++)
        tile[l / 4 + (c / 2) * 8][a * 8 + 2 * (l % 4) + c % 2] = z[a][c];
  } else {
#pragma unroll
    for (int r = 0; r < 16 / W; r++) {
      int i = row + w + r * W;
      if (i < end) {
        int stop = rp[i + 1];
        for (int k = rp[i]; k < stop; k += 32) {
          int j = k + l < stop ? int(ci[k + l]) * h : 0;
          float v = k + l < stop ? val[k + l] : 0.f;
#pragma unroll 4
          for (int u = 0; u < min(32, stop - k); u++) {
            int o = __shfl_sync(~0u, j, u);
            float a = __shfl_sync(~0u, v, u);
            if (f + l < h)
              s[r] = fmaf(a, x[o + f + l], s[r]);
          }
        }
      }
    }
  }
  __syncthreads();
  if (w < W && f + l < h) {
#pragma unroll
    for (int r = 0; r < 16 / W; r++) {
      int i = row + w + r * W;
      if (i < end)
        y[i * h + f + l] = s[r] + tile[w + r * W][l];
    }
  }
}
extern "C" int fused(int W, const int *desc, int n, const unsigned *A, const int *cols,
                     const int64_t *rp, const int64_t *ci, const float *val, const float *x,
                     float *y, int h, cudaStream_t s) {
  dim3 grid(n, (h + 31) / 32);
  if (W == 4)
    joint<4><<<grid, 160, 0, s>>>(desc, A, cols, rp, ci, val, x, y, h);
  else
    joint<8><<<grid, 288, 0, s>>>(desc, A, cols, rp, ci, val, x, y, h);
  return cudaGetLastError();
}
typedef int (*agg_t)(const int64_t *, const int64_t *, const float *, const float *, float *,
                     const int64_t *, int, const int64_t *, int, int, void *);
extern "C" int bands(agg_t agg, const int64_t *rp, const int64_t *ci, const float *val,
                     const int64_t *reg, const int64_t *hub, const int *rows, const int *p,
                     const unsigned *A, const int *cols, const int *mask, const int *cuts, int n,
                     const float *x, float *y, int h, cudaStream_t s) {
  for (int b = 0; b < n; b++) {
    auto a = cuts + 3 * b;
    if (a[3] > a[0] || a[4] > a[1]) {
      int rc = agg(rp, ci, val, x, y, reg ? reg + a[0] : nullptr, a[3] - a[0],
                   hub ? hub + a[1] : nullptr, a[4] - a[1], h, s);
      if (rc)
        return rc;
    }
    int start = a[2], end = a[5];
    if (start == end)
      continue;
#define GO(F)                                                                                      \
  finish<F><<<((end - start) * ((h + F - 1) / F) + 3) / 4, 128, 0, s>>>(rows, p, A, cols, mask, x, \
                                                                        y, h, start, end)
    if (h <= 8) {
      GO(8);
    } else if (h <= 16) {
      GO(16);
    } else {
      GO(32);
    }
  }
  return cudaGetLastError();
}
