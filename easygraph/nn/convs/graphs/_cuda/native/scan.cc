#include <cmath>
// No graph-conditioned thresholds. Same canonical CSR, row windows, column
// frequency order and prefix family as V2. Units are 1/256 logical byte.
#include <algorithm>
#include <cstdint>
#include <vector>
#include <cstring>
#include <cassert>
using namespace std;
using L = int64_t;
using U = uint32_t;
constexpr int K = 15, SCALE = 256;
struct Width {
  L edge, row, t16, t8, m16, strip, mstrip;
  Width() = default;
  void init(int h, const L *lam) {
    int f = h <= 8 ? 8 : h <= 16 ? 16 : 32;
    strip = (h + f - 1) / f;
    mstrip = (h + 15) / 16;
    edge = (4LL * h + 12 * ((h + 63) / 64)) * SCALE;
    row = 4LL * h * SCALE;
    t16 = strip * lam[f == 8 ? 0 : f == 16 ? 1 : 2];
    t8 = mstrip * lam[3];
    m16 = mstrip * lam[1];
  }
};
inline int div4(int n) { return (n + 3) / 4; }
struct State {
  int s, u, split, done, t, e, x, y, ab, dr, n, one, E, r, a, b;
  // Per-stripe metadata independent of TC tile count.
  inline int hdr8() const { return 80 + 36 * ((a + ab > 0) + (b + ab > 0)); }
  inline int hdrMix() const { return 40 + 68 * (x > 0) + 36 * (y > 0) * ((a > 0) + (b > 0)); }
  inline int io() const { return u + n + split - done; }
};
static_assert(sizeof(State) == 16 * sizeof(int));
struct Best {
  L gain = 0;
  double rank = 0;
  State v{};
  inline void accept(const State &z, L g, double penalty) {
    // Only local choice uses the guard, never charge the penalty twice.
    double r = double(g) - penalty;
    if (r > rank) {
      rank = r;
      gain = g;
      v = z;
    }
  }
};
struct CandidateColumn {
  int id;
  U mask;
};
inline int pop(U m) { return __builtin_popcount(m); }
template <class Mask>
void scan(int n, int nw, const int *rows, const L *p, const L *c, Mask *bits, L *out, int nh,
          const int *width, const int *active, const L *lam, L *aux, int *takes, int threads,
          int sm_count) {
  Width w[5];
  for (int j = 0; j < nh; j++)
    w[j].init(width[j], lam);
  int nq = 3 * nh;
  double penalty_scale[5] = {};
  {
    for (int j = 0; j < nh; j++) {
      int h = width[j];
      double limit = max(32., sqrt(double(p[n]) / sm_count) * min(1., h / 64.));
      // Original penalty in units of one FP32 feature row. w.row = 4*h*256.
      penalty_scale[j] = 3. * w[j].row / limit;
    }
  }
#pragma omp parallel num_threads(threads)
  {
    vector<U> mask(n);
    vector<int> ids;
    vector<CandidateColumn> ord;
    L agg[K][16] = {}, extra[K][6] = {};
#pragma omp for schedule(dynamic, 64)
    for (int z = 0; z < nw; z++) {
      int l = rows[2 * z], r = rows[2 * z + 1], N = r - l, E = p[r] - p[l];
      int deg[16], hist[17] = {}, pos[17] = {}, base = 0;
      ids.clear();
      for (int i = l; i < r; i++) {
        int lo = p[i], hi = p[i + 1];
        deg[i - l] = hi - lo;
        base += (hi - lo + 31) / 32;
        for (int k = lo; k < hi; k++) {
          int j = c[k];
          if (!mask[j])
            ids.push_back(j);
          mask[j] |= 1u << (i - l);
        }
      }
      assert(active[z]);
      for (int j : ids)
        hist[pop(mask[j])]++;
      for (int k = 15; k; k--)
        pos[k] = pos[k + 1] + hist[k + 1];
      ord.resize(ids.size());
      for (int j : ids) {
        U m = mask[j];
        ord[pos[pop(m)]++] = {j, m};
      }
      const int len = int(ord.size());
      int s = 0, split = 0, done = 0, dr = 0, a = 0, b = 0, ab = 0;
      U seen = 0;
      Best best[K];
      for (int low = 0; low < len; low += 4) {
        int u = min(low + 4, len);
        for (int k = low; k < u; k++) {
          U v = ord[k].mask;
          seen |= v;
          a += v < 256;
          b += !(v & 255);
          ab += (v >= 256) && bool(v & 255);
          s += pop(v);
          for (; v; v &= v - 1) {
            int rem = --deg[__builtin_ctz(v)];
            dr += !(rem & 31);
            done += !rem;
          }
        }
        split = pop(seen) - done;
        int t = div4(u), e = div4(a + ab) + div4(b + ab), x = div4(ab), y = div4(a) + div4(b);
        if (2 * x + y >= 2 * t) {
          x = t;
          y = 0;
        }
        State st = {s, u, split, done, t, e, x, y, ab, dr, N, 1, E, base, a, b};
        int hdr8 = st.hdr8() * SCALE, hmix = st.hdrMix() * SCALE;
        for (int j = 0; j < nh; j++) {
          const Width &v = w[j];
          L g = v.edge * s - v.row * st.io();
          // Original mixed-layout proxy for all three candidates.
          const double chain = x + 0.5 * y;
          const double penalty = chain * chain * penalty_scale[j];
          best[j].accept(st, g - v.t16 * t - v.strip * (88 * SCALE), penalty);
          best[nh + j].accept(st, g - v.row * ab - v.t8 * e - v.mstrip * hdr8, penalty);
          best[2 * nh + j].accept(st, g - v.m16 * x - v.t8 * y - v.mstrip * hmix, penalty);
        }
      }
      int taken[K];
      for (int j = 0; j < nq; j++) {
        const Best &win = best[j];
        const State &sel = win.v;
        int raw[16];
        memcpy(raw, &sel, sizeof(raw));
        for (int f = 0; f < 16; f++)
          agg[j][f] += raw[f];
        agg[j][12] += E - sel.E;
        agg[j][13] += base - sel.r;
        extra[j][0] += win.gain;
        extra[j][1] += sel.one * sel.hdr8();
        extra[j][2] += sel.one * sel.hdrMix();
        taken[j] = sel.u;
        takes[z * nq + j] = sel.u;
      }
      // Prefixes are nested; build run boundaries once, then tag source IDs.
      U tag = 0;
      int next = len;
      for (int k = 0; k < len; k++) {
        if (!k || k == next) {
          tag = 0;
          next = len;
          for (int j = 0; j < nq; j++)
            if (taken[j] > k) {
              tag |= 1u << j;
              next = min(next, taken[j]);
            }
        }
        mask[ord[k].id] = tag;
      }
      for (L i = p[l]; i < p[r]; i++)
        bits[i] = mask[c[i]];
      for (int j : ids)
        mask[j] = 0;
    }
#pragma omp critical
    for (int j = 0; j < nq; j++) {
      for (int k = 0; k < 16; k++)
        out[j * 16 + k] += agg[j][k];
      for (int k = 0; k < 3; k++)
        aux[j * 6 + k] += extra[j][k];
    }
  }
}
extern "C" void model(int n, int nw, const int *row, const L *p, const L *c, void *bits, L *out,
                      int nh, const int *hs, const int *active, const L *lam, L *aux, int *takes,
                      int sm_count, int threads) {
  assert(nh >= 1 && nh <= 5);
  if (nh <= 2)
    scan(n, nw, row, p, c, static_cast<uint8_t *>(bits), out, nh, hs, active, lam, aux, takes,
         threads, sm_count);
  else
    scan(n, nw, row, p, c, static_cast<uint16_t *>(bits), out, nh, hs, active, lam, aux, takes,
         threads, sm_count);
}
