// Measure one compact packing pass, independently of the user's graph.
// Half the edges in each synthetic row share 16 sources with the rest of
// the panel. The other half exercise the residual CSR write path.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <numeric>
#include <vector>
using L = int64_t;
using B = unsigned char;
using U = uint32_t;
extern "C" {
void scan(int, int, L *, L *, int *, B *, B *, int *, L *, int *, double *);
int factor16(int, L *, L *, float *, int *, int *, L *, int *, L *, float *, U *, int *, B *,
             const float *);
}
extern "C" double pack_ns_per_edge() try {
  using namespace std;
  using Timer = chrono::steady_clock;
  constexpr int n = 8192, degree = 32, e = n * degree, panels = n / 16;
  vector<L> p(n + 1), c(e), left(n), remaining(n + 1), ci(e);
  vector<float> factors(n, 0.125f), weights(e, 0.015625f), values(e);
  vector<int> rows(2 * panels), slot(e), tiles(panels), pt(panels + 1), cols(e);
  vector<U> codes(8 + 2 * e);
  vector<B> mask(e), has(n);
  vector<double> stats(panels * 8);
  for (int i = 0; i <= n; ++i)
    p[i] = i * degree;
  for (int i = 0; i < panels; ++i) {
    rows[2 * i] = 16 * i;
    rows[2 * i + 1] = 16 * (i + 1);
  }
  for (int i = 0; i < n; ++i)
    for (int k = 0; k < degree; ++k) {
      mask[p[i] + k] = k < 16;
      c[p[i] + k] = k < 16 ? (i / 16) * 16 + k : (i + 257 * k) % n;
    }
  double ns[5];
  for (int t = -1; t < 5; ++t) {
    const auto start = Timer::now();
    fill(stats.begin(), stats.end(), 0.);
    scan(n, panels, p.data(), c.data(), rows.data(), nullptr, mask.data(), slot.data(), left.data(),
         tiles.data(), stats.data());
    partial_sum(tiles.begin(), tiles.end(), pt.begin() + 1);
    partial_sum(left.begin(), left.end(), remaining.begin() + 1);
    if (pt.back() != 4 * panels || remaining.back() != e / 2)
      return -1;
    fill_n(codes.begin(), 8 + pt.back() * 8, 0u);
    if (factor16(panels, p.data(), c.data(), weights.data(), rows.data(), slot.data(),
                 remaining.data(), pt.data(), ci.data(), values.data(), codes.data(), cols.data(),
                 has.data(), factors.data()))
      return -1;
    if (t >= 0)
      ns[t] = chrono::duration<double, nano>(Timer::now() - start).count() / e;
  }
  sort(ns, ns + 5);
  return ns[2];
} catch (...) {
  return -1;
}
