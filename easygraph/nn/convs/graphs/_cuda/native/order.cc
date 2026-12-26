#include <algorithm>
#include <vector>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <cstring>
#include <cassert>
using namespace std;
using L = int64_t;
using U = uint32_t;
using K = uint64_t;
extern "C" void permute(int nt, int n, L *p, L *c, U *v, L *q, L *inv, L *rp, L *ci, U *rv) {
  rp[0] = 0;
  for (int i = 0; i < n; i++) {
    inv[q[i]] = i;
    rp[i + 1] = rp[i] + p[q[i] + 1] - p[q[i]];
  }
#pragma omp parallel num_threads(nt)
  {
    vector<K> buf, tmp;
#pragma omp for schedule(dynamic, 128)
    for (int i = 0; i < n; i++) {
      int m = rp[i + 1] - rp[i];
      L off = p[q[i]];
      buf.resize(m);
      bool sorted = true;
      K last = 0;
      for (int j = 0; j < m; j++) {
        K z = (K(inv[c[off + j]]) << 32) | v[off + j];
        sorted &= z >= last;
        buf[j] = last = z;
      }
      if (!sorted && m < 512)
        sort(buf.begin(), buf.end());
      else if (!sorted) {
        tmp.resize(m);
        for (int sh = 32; sh < 64 && (K(n - 1) >> (sh - 32)); sh += 8) {
          int pos[256] = {};
          for (K x : buf)
            pos[(x >> sh) & 255]++;
          int a = 0;
          for (int &v : pos) {
            int t = v;
            v = a;
            a += t;
          }
          for (K x : buf)
            tmp[pos[(x >> sh) & 255]++] = x;
          buf.swap(tmp);
        }
      }
      for (int j = 0; j < m; j++) {
        K z = buf[j];
        ci[rp[i] + j] = z >> 32;
        rv[rp[i] + j] = U(z);
      }
    }
  }
}
