#include <algorithm>
#include <vector>
#include <cstdint>
#include <cstring>
#include <numeric>
using namespace std;
using L = int64_t;
using U = uint32_t;
extern "C" void pack16(int nt, int m, L *rp, L *c, float *v, L *q, L *inv, int *rows, int *slot,
                       L *p, int *pt, L *ci, float *val, U *A, int *cols, unsigned char *has) {
#pragma omp parallel for num_threads(nt) schedule(dynamic, 32)
  for (int t = 0; t < m; t++) {
    int lo = rows[2 * t], hi = rows[2 * t + 1];
    L off = pt[t];
    for (int i = lo; i < hi; i++) {
      L dst = p[i];
      int r = q[i];
      bool any = false;
      for (L j = rp[r]; j < rp[r + 1]; j++) {
        int k = slot[j], x = inv[c[j]];
        if (k < 0) {
          ci[dst] = x;
          val[dst++] = v[j];
        } else {
          any = true;
          U u;
          memcpy(&u, v + j, 4);
          A[(off + k / 4) * 64 + 4 * (i - lo) + k % 4] = (u + 4096u) & ~8191u;
          cols[off * 4 + k] = x;
        }
      }
      has[i] = any;
    }
  }
}

extern "C" int factor16(int m, L *rp, L *c, float *v, int *rows, int *slot, L *p, int *pt, L *ci,
                        float *val, U *A, int *cols, unsigned char *has, const float *f) {
  int bad = 0;
#pragma omp parallel for num_threads(8) schedule(dynamic, 32) reduction(+ : bad)
  for (int t = 0; t < m; t++) {
    int lo = rows[2 * t], hi = rows[2 * t + 1];
    L off = pt[t];
    for (int i = lo; i < hi; i++) {
      L dst = p[i];
      bool any = false;
      for (L j = rp[i]; j < rp[i + 1]; j++) {
        int k = slot[j], x = c[j];
        if (k < 0) {
          ci[dst] = x;
          val[dst++] = v[j];
        } else {
          any = true;
          L z = off * 4 + k;
          bad += f[i] * f[x] != v[j];
          if (!A[8 + 2 * z + 1]) {
            memcpy(A + 8 + 2 * z, f + x, 4);
            cols[z] = x;
          }
          A[8 + 2 * z + 1] |= 1u << (i - lo);
        }
      }
      has[i] = any;
    }
  }
  return bad;
}
// The uncommon mixed 8/16 layout has its own column order. Validate every packed slot.
extern "C" int encode(int m, int H, int half, int *d, U *src, int *cols, U *A, const float *f) {
  int bad = 0;
#pragma omp parallel for num_threads(8) schedule(dynamic, 32) reduction(+ : bad)
  for (int t = 0; t < m; t++) {
    int *r = d + 10 * t;
    int k0 = H == 16 ? 2 : 4 + half;
    for (int k = r[k0]; k < r[k0 + 1]; k++)
      for (int j = 0; j < 4; j++) {
        L z = 4LL * k + j;
        int x = cols[z];
        if (x < 0)
          continue;
        memcpy(A + 8 + 2 * z, f + x, 4);
        for (int i = 0; i < H; i++) {
          U want = src[(L)k * H * 4 + 4 * i + j];
          if (!want)
            continue;
          int y = r[0] + (H == 16 ? 0 : 8 * half) + i;
          float v = f[y] * f[x];
          U u;
          memcpy(&u, &v, 4);
          bad += ((u + 4096u) & ~8191u) != want;
          A[8 + 2 * z + 1] |= 1u << i;
        }
      }
  }
  return bad;
}
