#include "mixmap.cuh"
struct Plan {
  const L *p, *c, *reg, *hub;
  const float *v;
  const int *d, *pt, *cols, *bits, *zero, *more;
  const U *A, *B;
  const unsigned char *has;
  agg_t agg;
  int m;
};
static int launch(const Plan &a, const int *lo, const int *hi, bool tc, bool prior, const float *x,
                  float *y, int h, cudaStream_t s) {
  if (tc) {
    int start = lo[2], end = hi[2], n = end - start;
    if (!n)
      return 0;
    if (!a.m) {
#define TILE(F)                                                                                    \
  finish<F><<<((end - start) * ((h + F - 1) / F) + 3) / 4, 128, 0, s>>>(                           \
      a.d, a.pt, a.A, a.cols, prior ? a.bits : a.zero, x, y, h, start, end)
      if (h <= 8) {
        TILE(8);
      } else if (h <= 16) {
        TILE(16);
      } else {
        TILE(32);
      }
    } else {
      int grid = (n * ((h + 15) / 16) * (a.m == 1 ? 2 : 1) + 3) / 4;
#define MAP(M, P)                                                                                  \
  mapped<M, P>                                                                                     \
      <<<grid, 128, 0, s>>>(a.d + 10 * start, n, a.A, a.cols, a.B, a.more, a.p, a.c, a.v, x, y, h)
      if (prior) {
        if (a.m == 1) {
          MAP(1, true);
        } else if (a.m == 2) {
          MAP(2, true);
        } else {
          MAP(3, true);
        }
      } else {
        if (a.m == 1) {
          MAP(1, false);
        } else if (a.m == 2) {
          MAP(2, false);
        } else {
          MAP(3, false);
        }
      }
    }
  } else {
    int nr = hi[0] - lo[0], nh = hi[1] - lo[1];
    if (!nr && !nh)
      return 0;
    const L *r = nr ? a.reg + lo[0] : nullptr, *b = nh ? a.hub + lo[1] : nullptr;
    if (prior)
      return a.agg(a.p, a.c, a.v, x, y, r, nr, b, nh, h, s);
    if (nr)
      aggregate_rows<false>
          <<<dim3((nr + 7) / 8, (h + 63) / 64), 256, 0, s>>>(a.p, a.c, a.v, x, y, r, nr, h, a.has);
    if (nh)
      aggregate_rows<true>
          <<<dim3(nh, (h + 63) / 64), 256, 0, s>>>(a.p, a.c, a.v, x, y, b, nh, h, a.has);
  }
  return cudaGetLastError();
}
#define CHECK(x)                                                                                   \
  do {                                                                                             \
    int rc = (x);                                                                                  \
    if (rc)                                                                                        \
      return rc;                                                                                   \
  } while (0)
struct Pair {
  cudaStream_t side;
  cudaEvent_t ready, done;
};
extern "C" int create_pair(Pair *q) {
  CHECK(cudaStreamCreateWithFlags(&q->side, cudaStreamNonBlocking));
  CHECK(cudaEventCreateWithFlags(&q->ready, cudaEventDisableTiming));
  CHECK(cudaEventCreateWithFlags(&q->done, cudaEventDisableTiming));
  return 0;
}
extern "C" int destroy_pair(Pair *q) {
  CHECK(cudaStreamDestroy(q->side));
  CHECK(cudaEventDestroy(q->ready));
  CHECK(cudaEventDestroy(q->done));
  return 0;
}
