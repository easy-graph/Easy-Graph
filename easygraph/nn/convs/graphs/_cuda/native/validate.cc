#include <cstdint>
extern "C" int validate(int n, int e, const int64_t *p, const int64_t *c) {
  if (p[0] != 0 || p[n] != e)
    return 1;
  int bad = 0;
#pragma omp parallel for num_threads(8) reduction(| : bad)
  for (int i = 0; i < n; i++) {
    if (p[i] < 0 || p[i] >= p[i + 1] || p[i + 1] > e) {
      bad = 1;
      continue;
    }
    for (auto j = p[i]; j < p[i + 1]; j++)
      if (c[j] < 0 || c[j] >= n || (j > p[i] && c[j] <= c[j - 1]))
        bad = 1;
  }
  return bad;
}
