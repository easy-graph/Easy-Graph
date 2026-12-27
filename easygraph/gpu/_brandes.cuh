// NVRTC receives both files concatenated, NVCC resolves the include.
#ifndef EASYGRAPH_SOURCE_PRIMITIVES_DEFINED
#include "_centrality.cuh"
#endif

template <bool packed, class Cost>
static __device__ __forceinline__ bool
tight(double a, double b, const Cost *weights, int i, int bias) {
  if (!(a < b) || !isfinite(b))
    return false;
  double w =
      packed
          ? bias +
                ((static_cast<unsigned>(weights[i >> 1]) >> (4 * (i & 1))) & 15)
          : static_cast<double>(weights[i]);
  return a + w == b;
}

// Keep a short prefix with the normal vertex queue. Extra warps consume
// the remaining pieces without holding every other block at the barrier.
template <int chunk>
static __device__ __forceinline__ int row_end(const int *ptr, int v) {
  return chunk && ptr[v + 1] - ptr[v] > chunk ? ptr[v] + chunk : ptr[v + 1];
}

template <bool unit, bool packed, int chunk, class Cost, class Distance>
static __device__ __forceinline__ void
visit_successor(int v, int step, int limit, int lanes, int lane, int level,
                double distance, const int *ptr, const int *col,
                const Cost *weights, const Distance *d, int bias,
                int *remaining, double *sigma, int *count, int *ready_flag,
                int *next) {
  for (long long j = (long long)step + lane; j < limit; j += lanes) {
    int w = col[j];
    bool emit;
    if (unit) {
      int prior = atomicCAS(remaining + w, -1, level + 1);
      if (prior != -1 && prior != level + 1)
        continue;
      add_score(sigma + w, sigma[v]);
      emit = prior == -1;
    } else {
      if (!tight<packed>(distance, d[w], weights, j, bias))
        continue;
      add_score(sigma + w, sigma[v]);
      emit = atomicSub(remaining + w, 1) == 1;
    }
    if (emit) {
      // The next queue has at most n-1 entries. Its sign bit records
      // whether this source needs the piece list at the next level.
      if (chunk && ptr[w + 1] - ptr[w] > chunk) {
        if (!unit)
          atomicExch(remaining + w, -(level + 1));
        atomicOr(count, ~0x7fffffff);
      }
      unsigned ready = __activemask();
      int owner = __ffs(ready) - 1;
      int pos = 0, rank = threadIdx.x & 31;
      if (rank == owner) {
        pos = atomicAdd(count, __popc(ready));
        if (chunk)
          pos &= 0x7fffffff;
      }
      pos = __shfl_sync(ready, pos, owner) + __popc(ready & ((1u << rank) - 1));
      next[pos] = w;
      if (!pos)
        atomicExch(ready_flag, 1);
    }
  }
}

template <bool unit, bool packed, class Cost, class Distance>
static __device__ __forceinline__ double
backward_sum(int begin, int limit, int lane, int lanes, unsigned mask,
             int level, double distance, const int *col, const Cost *weights,
             const Distance *d, int bias, const int *remaining,
             const double *sigma) {
  double sum = 0.;
  for (long long j = (long long)begin + lane; j < limit; j += lanes) {
    int w = col[j];
    if (unit ? remaining[w] == level + 1
             : tight<packed>(distance, d[w], weights, j, bias))
      sum += sigma[w];
  }
  for (int step = lanes >> 1; step; step >>= 1)
    sum += __shfl_down_sync(mask, sum, step, lanes);
  return sum;
}

// Each stripe owns one source. For strictly positive distances the tight
// edges form a DAG, even when two equal-cost paths have different hop counts.
// Peel predecessor counts in parallel, then revisit the same layers in reverse.
template <bool unit, bool packed, bool local, int chunk = 0, class Group,
          class Cost, class Distance>
static __device__ __forceinline__ void
dependency_row(Group group, int tid, int stride, bool leader, int source, int n,
               const int *ptr, const int *col, const Cost *weights,
               const Distance *d, int *remaining, int *queue, int *cuts,
               int *counts, int *flags, double *sigma, double *scores,
               int endpoints, int bias, const int2 *pieces = nullptr,
               double *partial = nullptr, double *closeness = nullptr) {
  const int count = chunk ? pieces[0].x : 0;
  const int piece_size = chunk ? chunk : 1;
  const int rank = tid & 31;
  // Each vertex changes role exactly once. After the level barrier its
  // predecessors need only the coefficient, never the old path count.
  for (long long v = tid; v < n; v += stride) {
    remaining[v] = unit ? (v == source ? 0 : -1) : 0;
    sigma[v] = (v == source);
  }
  if (!tid) {
    queue[0] = source;
    counts[0] = counts[1] = counts[2] = 0;
  }
  if (leader)
    flags[0] = flags[1] = flags[2] = 0;
  group.sync();
  if (!unit)
    for (long long v = tid / 4; v < n; v += stride / 4) {
      double distance = d[v];
      if (!isfinite(distance))
        continue;
      for (long long j = (long long)ptr[v] + (tid & 3);
           j < row_end<chunk>(ptr, v); j += 4) {
        int w = col[j];
        if (tight<packed>(distance, d[w], weights, j, bias))
          atomicAdd(remaining + w, 1);
      }
    }
  if (!unit && chunk) {
    for (int i = 1 + (tid >> 5); i <= count; i += stride >> 5) {
      int2 task = pieces[i];
      int v = task.x;
      double distance = d[v];
      if (!isfinite(distance))
        continue;
      int limit =
          ptr[v + 1] - task.y > piece_size ? task.y + piece_size : ptr[v + 1];
      for (long long j = (long long)task.y + rank; j < limit; j += 32) {
        int w = col[j];
        if (tight<packed>(distance, d[w], weights, j, bias))
          atomicAdd(remaining + w, 1);
      }
    }
  }
  if (!unit)
    group.sync();

  const int tile =
      local ? 4
            : (n <= 8192 ? (chunk ? 32 : 16)
                         : (chunk && unit && stride <= 65536 ? 4 : 8));
  int begin = 0, end = 1, level = 0;
  bool split = chunk && ptr[source + 1] - ptr[source] > chunk;
  long long distance_sum = 0;
  for (;;) {
    if (leader)
      flags[(level + 1) % 3] = 0;
    if (!tid) {
      counts[(level + 2) % 3] = 0;
      cuts[level] = split ? ~begin : begin;
    }
    int lanes = end - begin <= stride / 16 ? 32 : tile;
    for (long long i = begin + (long long)tid / lanes; i < end;
         i += stride / lanes) {
      int v = queue[i];
      double distance = unit ? 0. : d[v];
      visit_successor<unit, packed, chunk>(
          v, ptr[v], row_end<chunk>(ptr, v), lanes, tid % lanes, level,
          distance, ptr, col, weights, d, bias, remaining, sigma,
          counts + (level + 1) % 3, flags + level % 3, queue + end);
    }
    if (split) {
      for (int i = 1 + (tid >> 5); i <= count; i += stride >> 5) {
        int2 task = pieces[i];
        int v = task.x;
        // Newly enqueued vertices first become active at the next barrier.
        int stamp = level && !rank ? atomicAdd(remaining + v, 0) : 0;
        stamp = __shfl_sync(0xffffffffu, stamp, 0);
        if (level == 0 ? v != source : stamp != (unit ? level : -level))
          continue;
        int limit =
            ptr[v + 1] - task.y > piece_size ? task.y + piece_size : ptr[v + 1];
        visit_successor<unit, packed, chunk>(
            v, task.y, limit, 32, rank, level, unit ? 0. : d[v], ptr, col,
            weights, d, bias, remaining, sigma, counts + (level + 1) % 3,
            flags + level % 3, queue + end);
      }
    }
    group.sync();
    if (!flags[level % 3])
      break;
    ++level;
    begin = end;
    int next = counts[level % 3];
    split = chunk && next < 0;
    end += chunk ? (next & 0x7fffffff) : next;
    // For unit costs each new vertex at this barrier is exactly 'level'
    // edges from the source. The optional scalar needs no distance row.
    if (unit && closeness && !tid)
      distance_sum += (long long)(end - begin) * level;
  }
  if (unit && closeness && !tid) {
    double reached = end - 1;
    *closeness = distance_sum > 0 && n > 1
                     ? reached * reached / ((double)(n - 1) * distance_sum)
                     : 0.;
  }
  if (!tid && endpoints)
    add_score(scores + source, (double)(end - 1));
  for (; level >= 0; --level) {
    begin = cuts[level];
    split = chunk && begin < 0;
    if (split)
      begin = ~begin;
    if (split && level > 0) {
      for (int i = 1 + (tid >> 5); i <= count; i += stride >> 5) {
        int2 task = pieces[i];
        int v = task.x;
        if (remaining[v] != (unit ? level : -level))
          continue;
        int limit =
            ptr[v + 1] - task.y > piece_size ? task.y + piece_size : ptr[v + 1];
        double part = backward_sum<unit, packed>(
            task.y, limit, rank, 32, 0xffffffffu, level, unit ? 0. : d[v], col,
            weights, d, bias, remaining, sigma);
        if (!rank)
          partial[task.y / piece_size - 1] = part;
      }
    }
    // Stripes can have different active rows but share the grid barrier.
    if (chunk && level > 0)
      group.sync();
    // A sparse layer has room for a full warp per vertex. With
    // many live rows, use shorter groups to keep more rows in flight.
    int lanes = end - begin <= stride / 16 ? 32 : tile;
    int lane = tid % lanes;
    unsigned mask = (0xffffffffu >> (32 - lanes)) << (tid % 32 - lane);
    for (long long i = begin + (long long)tid / lanes; i < end;
         i += stride / lanes) {
      int v = queue[i];
      if (v == source)
        continue;
      double sum = backward_sum<unit, packed>(
          ptr[v], row_end<chunk>(ptr, v), lane, lanes, mask, level,
          unit ? 0. : d[v], col, weights, d, bias, remaining, sigma);
      if (lane)
        continue;
      if (chunk) {
        // Each tail starts a whole chunk after its predecessor. The CSR
        // offset divided by chunk is a unique, bounded partial-sum slot.
        for (long long j = (long long)ptr[v] + piece_size; j < ptr[v + 1];
             j += piece_size)
          sum += partial[j / piece_size - 1];
      }
      // Store the successor coefficient once, instead of dividing
      // by its path count at every incoming edge.
      sum *= sigma[v];
      sigma[v] = (1. + sum) / sigma[v];
      add_score(scores + v, sum + endpoints);
    }
    group.sync();
    end = begin;
  }
}
