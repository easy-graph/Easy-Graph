#include <vector>
#include <algorithm>
#include <cmath>
using namespace std;
using L = long;
using B = unsigned char;
extern "C" void scan(int n, int m, L *p, L *c, int *rows, B *freq, B *mask, int *slot, L *left,
                     int *tiles, double *stats) {
#pragma omp parallel num_threads(8)
  {
    vector<int> ix(n, -1), touch;
    vector<int> cnt;
#pragma omp for schedule(dynamic, 64)
    for (int t = 0; t < m; t++) {
      int l = rows[2 * t], h = rows[2 * t + 1];
      touch.clear();
      cnt.clear();
      double *s = stats + 8 * t;
      for (int i = l; i < h; i++) {
        int k = 0;
        for (L j = p[i]; j < p[i + 1]; j++) {
          if (mask && !mask[j]) {
            slot[j] = -1;
            continue;
          }
          int x = c[j];
          if (ix[x] < 0) {
            ix[x] = touch.size();
            touch.push_back(x);
            cnt.push_back(0);
          }
          int u = ix[x];
          cnt[u]++;
          k++;
          if (mask)
            slot[j] = u;
        }
        int d = p[i + 1] - p[i];
        left[i] = d - k;
        s[0] += k;
        s[1] += k > 0 && k < d;
        s[2] += k > 0 && k == d;
        s[3] += (d + 31) / 32 - (d - k + 31) / 32;
        s[4] += (d + 31) / 32;
        s[5] += double(d) * d;
      }
      if (!mask)
        for (L j = p[l]; j < p[h]; j++)
          freq[j] = cnt[ix[c[j]]];
      tiles[t] = (touch.size() + 3) / 4;
      s[6] = touch.size();
      s[7] = tiles[t];
      for (int x : touch)
        ix[x] = -1;
    }
  }
}
