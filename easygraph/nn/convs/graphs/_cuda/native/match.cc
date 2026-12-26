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
struct G {
  int begin, end, n, degree;
  array<int, 16> row;
};
struct Col {
  int count, start, stop, stamp;
};
struct Worker {
  vector<int> index, keys, ids, next, post, score, seen;
  vector<Col> col;
  vector<G> g, h;
  explicit Worker(int n) : index(n, -1) {}
  void run(int l, int r, L *p, L *c, L *q, L *rowmap) {
    // Compress partition-local IDs. Keep original union sizes for normalization.
    keys.clear();
    col.clear();
    ids.clear();
    g.resize(r - l);
    int E = 0;
    for (int i = l; i < r; i++)
      E += p[rowmap[i] + 1] - p[rowmap[i]];
    ids.reserve(E);
    next.reserve(E);
    for (int i = l; i < r; i++) {
      int b = ids.size();
      int r0 = rowmap[i];
      for (L e = p[r0]; e < p[r0 + 1]; e++) {
        int x = c[e], j = index[x];
        if (j < 0) {
          index[x] = j = keys.size();
          keys.push_back(x);
          col.push_back({0, 0, 0, -1});
        }
        col[j].count++;
        ids.push_back(j);
      }
      g[i - l] = {b, int(ids.size()), 1, int(p[r0 + 1] - p[r0]), {i}};
    }
    for (int x : keys)
      index[x] = -1;
    for (int level = 0; level < 4; level++) {
      int n = g.size(), total = 0;
      for (auto &x : col) {
        x.start = x.stop = total;
        if (x.count > 1)
          total += x.count;
        x.stamp = -1;
      }
      post.resize(total);
      for (int i = 0; i < n; i++)
        for (int k = g[i].begin; k < g[i].end; k++) {
          auto &x = col[ids[k]];
          if (x.count > 1)
            post[x.stop++] = i;
        }
      live.resize(col.size());
      for (int k = 0; k < (int)col.size(); k++) {
        live[k] = col[k].count > 1;
        col[k].count = 0;
      }
      h.clear();
      h.reserve((n + 1) / 2);
      next.clear();
      score.assign(n, 0);
      seen.resize(n + 1);
      for (int i = 0; i < n; i++) {
        auto &a = g[i];
        int nt = 0;
        for (int k = a.begin; k < a.end; k++) {
          auto &x = col[ids[k]];
          if (x.start >= x.stop)
            continue;
          int pos = ++x.start;
          if (a.n < 0)
            continue;
          // Always count the same next 32 postings, including already matched groups.
          int stop = min(pos + 32, x.stop);
          for (; pos < stop; pos++) {
            int u = post[pos];
            seen[nt] = u;
            nt += score[u]++ == 0;
          }
        }
        if (a.n < 0)
          continue;
        int j = i + 1;
        while (j < n && g[j].n < 0)
          j++;
        double best = 0;
        for (int k = 0; k < nt; k++) {
          int u = seen[k], v = score[u];
          score[u] = 0;
          if (g[u].n != a.n)
            continue;
          int den = a.degree + g[u].degree;
          if (double(v) * v < best * best * den * (1. - 1e-12))
            continue;
          double val = v / sqrt(double(den));
          if (val > best || (val == best && u < j)) {
            best = val;
            j = u;
          }
        }
        G z = a;
        z.begin = next.size();
        if (j < n) {
          copy_n(g[j].row.begin(), g[j].n, z.row.begin() + z.n);
          z.n += g[j].n;
          z.degree += g[j].degree;
          g[j].n = -1;
        }
        // Singletons never participate in another match. The final merge only needs IDs.
        if (level < 3) {
          auto add = [&](G &v) {
            for (int k = v.begin; k < v.end; k++) {
              int id = ids[k];
              auto &x = col[id];
              // A column shared at this level has a nonempty original posting interval.
              if (!live[id])
                continue;
              if (x.stamp == i) {
                z.degree--;
                continue;
              }
              x.stamp = i;
              x.count++;
              next.push_back(id);
            }
          };
          add(a);
          if (j < n)
            add(g[j]);
        }
        z.end = next.size();
        h.push_back(z);
      }
      g.swap(h);
      ids.swap(next);
    }
    for (auto &a : g)
      for (int j = 0; j < a.n; j++)
        q[l++] = a.row[j];
  }
  vector<char> live;
};

extern "C" void logical(int nb, L *b, L *p, L *c, L *q, L *rowmap) {
  vector<int> jobs(nb);
  iota(jobs.begin(), jobs.end(), 0);
  vector<L> work(nb);
  for (int t = 0; t < nb; t++)
    for (int j = b[t]; j < b[t + 1]; j++)
      work[t] += p[rowmap[j] + 1] - p[rowmap[j]];
  sort(jobs.begin(), jobs.end(), [&](int i, int j) { return work[i] > work[j]; });
#pragma omp parallel num_threads(16)
  {
    Worker w(b[nb]);
#pragma omp for schedule(dynamic, 1)
    for (int k = 0; k < nb; k++) {
      int t = jobs[k];
      w.run(b[t], b[t + 1], p, c, q, rowmap);
    }
  }
}
