// Exact Guard equivalent-byte costs, in units of 1/256 byte. No edge scan.
// Per-window work is derived from CPU data already computed by pack().
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>
using I = int64_t;

static inline I delta(I a, I b) { return a > b ? a - b : b - a; }
extern "C" int stream_cut(int mode, int h, int nw, const int *rows, const I *ptr,
                          const double *counts, const int *desc, const int *halfcols, I lambda16,
                          I lambda8, I C, I T, int windows) {
  if (nw < 2 || h < 1)
    return -1;
  const int F = mode ? 16 : (h <= 8 ? 8 : h <= 16 ? 16 : 32), strips = (h + F - 1) / F;
  const I row = I(4) * h * 256, edge = row + 12LL * ((h + 63) / 64) * 256, total = C + T;
  const I inf = std::numeric_limits<I>::max();
  I smallest = inf, tc = 0, csr = 0;
  int pos = -1, j = 0;
  for (int i = 0; i < nw; i++) {
    const int l = rows[2 * i], r = rows[2 * i + 1];
    const auto z = counts + 8 * i;
    const I sp = I(z[0]), split = I(z[1]), done = I(z[2]);
    csr += edge * (ptr[r] - ptr[l] - sp) + row * (r - l - done);
    if (sp) {
      I cols = I(z[6]), x = I(z[7]), y = 0, meta = 88;
      if (mode) {
        const int *d = desc + 10 * j;
        if (d[0] != l || d[1] != r)
          return -2;
        x = d[3] - d[2];
        y = d[6] - d[4];
        I halves = (d[5] > d[4]) + (d[6] > d[5]);
        meta = mode == 1 ? 80 + 36 * halves : 40 + 68 * (x > 0) + 36 * halves;
        if (mode == 1) {
          cols = 0;
          for (int k = 4 * d[4]; k < 4 * d[6]; k++)
            cols += halfcols[k] >= 0;
        }
      }
      tc += row * (cols + r - l + split) + strips * (meta * 256 + x * lambda16 + y * lambda8);
      ++j;
    }

    if (i + 1 == nw)
      break;
    I gap = delta(2 * (tc + csr), total);
    if (gap < smallest) {
      smallest = gap;
      pos = i + 1;
    }
  }
  if (csr != C || tc != T || j != windows)
    return -3;
  return pos;
}
