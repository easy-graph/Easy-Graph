#include <cstdint>
using U = uint32_t;
inline int kind(U *a, int j) {
  U x = 0, y = 0;
  for (int r = 0; r < 8; r++) {
    x |= a[4 * r + j];
    y |= a[32 + 4 * r + j];
  }
  return !!x + 2 * !!y;
}
extern "C" void counts(int n, int *pt, U *A, int *sz, int pure8) {
#pragma omp parallel for num_threads(8) schedule(dynamic, 64)
  for (int i = 0; i < n; i++) {
    int h[4] = {};
    for (int k = pt[i]; k < pt[i + 1]; k++)
      for (int j = 0; j < 4; j++)
        h[kind(A + 64LL * k, j)]++;
    auto t = [](int x) { return (x + 3) / 4; };
    int *d = sz + 4 * i;
    int all = t(h[1] + h[2] + h[3]);
    if (pure8) {
      d[0] = 0;
      d[1] = t(h[1] + h[3]);
      d[2] = t(h[2] + h[3]);
      d[3] = 0;
    } else if (2 * t(h[3]) + t(h[1]) + t(h[2]) >= 2 * all) {
      d[0] = all;
      d[1] = d[2] = 0;
      d[3] = 1;
    } else {
      d[0] = t(h[3]);
      d[1] = t(h[1]);
      d[2] = t(h[2]);
      d[3] = 0;
    }
  }
}
extern "C" void repack(int n, int *pt, U *A, int *C, int *sz, int *desc, U *B, int *D, U *E, int *F,
                       int pure8) {
#pragma omp parallel for num_threads(8) schedule(dynamic, 64)
  for (int i = 0; i < n; i++) {
    int *d = desc + 10 * i, l = 0, h[2] = {};
    for (int k = pt[i]; k < pt[i + 1]; k++)
      for (int j = 0; j < 4; j++) {
        U *a = A + 64LL * k;
        int m = kind(a, j);
        if (!m)
          continue;
        if (sz[4 * i + 3] || (!pure8 && m == 3)) {
          int z = d[2] + l / 4, t = l++ % 4;
          D[4 * z + t] = C[4 * k + j];
          for (int r = 0; r < 16; r++)
            B[64LL * z + 4 * r + t] = a[4 * r + j];
        } else
          for (int b = 0; b < 2; b++)
            if (m >> b & 1) {
              int z = d[4 + b] + h[b] / 4, t = h[b]++ % 4;
              F[4 * z + t] = C[4 * k + j];
              for (int r = 0; r < 8; r++)
                E[32LL * z + 4 * r + t] = a[32 * b + 4 * r + j];
            }
      }
  }
}
