#define EASYGRAPH_SOURCE_PRIMITIVES_DEFINED 1

// Used by both CuPy (NVRTC) and the optional compiled CUDA extension.
// Keep this unit self-contained so it also works in a binary wheel.
static __device__ __forceinline__ void add_score(double *dst, double value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
  auto *word = reinterpret_cast<unsigned long long *>(dst);
  unsigned long long old = *word, expected;
  do {
    expected = old;
    old =
        atomicCAS(word, expected,
                  __double_as_longlong(value + __longlong_as_double(expected)));
  } while (old != expected);
#else
  atomicAdd(dst, value);
#endif
}

// One block owns one source. Only reachability, distances and the current
// frontier are needed for closeness. Brandes also records the shortest-path
// multiplicities and reverses the same level order to accumulate dependencies.
static __device__ __forceinline__ void
frontier_source(const int *offsets, const int *cols, int source, int *dist,
                long long width, int *order, double *sigma, double *scores,
                double *closeness, int n, int bc, int endpoints, bool paired = false) {
  int lane = threadIdx.x;
  __shared__ int start, stop, size, depth;
  __shared__ long long distance_sum;
  __shared__ int level_begin[64];
  for (long long v = lane; v < width; v += blockDim.x) {
    dist[v] = bc ? -1 : 0;
    if (bc)
      sigma[v] = 0.;
  }
  __syncthreads();
  if (lane == 0) {
    start = 0;
    stop = size = 1;
    depth = 0;
    distance_sum = 0;
    order[0] = source;
    if (bc) {
      level_begin[0] = 0;
      dist[source] = 0;
      sigma[source] = 1.;
    } else
      ((unsigned *)dist)[source >> 5] = 1u << (source & 31);
  }
  __syncthreads();
  while (start < stop) {
    int lanes = (stop - start <= 8) ? 16 : (offsets[n] < 5LL * n ? 2 : 4);
    for (long long i = start + (long long)lane / lanes; i < stop;
         i += blockDim.x / lanes) {
      int v = order[i];
      for (long long j = (long long)offsets[v] + lane % lanes;
           j < offsets[v + 1]; j += lanes) {
        int w = (int)cols[j];
        bool first;
        if (bc) {
          int old = atomicCAS(dist + w, -1, depth + 1);
          first = old == -1;
          if (first || old == depth + 1)
            add_score(sigma + w, sigma[v]);
        } else {
          unsigned mask = 1u << (w & 31);
          first = !(atomicOr(((unsigned *)dist) + (w >> 5), mask) & mask);
        }
        if (first)
          order[atomicAdd(&size, 1)] = w;
      }
    }
    __syncthreads();
    if (lane == 0) {
      start = stop;
      stop = size;
      if (start < stop) {
        ++depth;
        if (bc && depth < 64)
          level_begin[depth] = start;
        distance_sum += (long long)(stop - start) * depth;
      }
    }
    __syncthreads();
  }
  if (!bc || paired) {
    if (lane == 0)
      *closeness = (distance_sum > 0 && n > 1)
                       ? (double)(size - 1) * (size - 1) /
                             ((double)(n - 1) * distance_sum)
                       : 0.;
    if (!bc)
      return;
  }
  if (lane == 0 && endpoints)
    add_score(scores + source, (double)(size - 1));
  // Finish every warp's final BFS test before reusing start and stop.
  if (depth >= 64)
    __syncthreads();
  // Small-diameter graphs keep all layer starts in shared memory. For a
  // deeper graph, the BFS queue is ordered by distance, including ties.
  for (int level = depth; level >= 0; --level) {
    int first, last;
    if (depth < 64) {
      first = level_begin[level];
      last = (level == depth) ? size : level_begin[level + 1];
    } else {
      if (lane == 0) {
        stop = (level == depth) ? size : start;
        int lo = 0, hi = stop;
        if (level < 64)
          lo = level_begin[level];
        else if (stop <= 1 || dist[order[stop - 2]] < level)
          lo = stop - 1;
        else
          while (lo < hi) {
            int mid = lo + (hi - lo) / 2;
            if (dist[order[mid]] < level)
              lo = mid + 1;
            else
              hi = mid;
          }
        start = lo;
      }
      __syncthreads();
      first = start;
      last = stop;
    }
    int lanes = last - first <= 8 ? 16 : (offsets[n] < 5LL * n ? 2 : 4);
    int line = lane % lanes;
    unsigned mask = (0xffffffffu >> (32 - lanes)) << (lane % 32 - line);
    for (long long i = first + (long long)lane / lanes; i < last;
         i += blockDim.x / lanes) {
      int v = order[i];
      if (v == source)
        continue;
      double contribution = 0.;
      for (long long j = (long long)offsets[v] + line; j < offsets[v + 1];
           j += lanes) {
        int w = cols[j];
        if (dist[w] == level + 1)
          contribution += sigma[w];
      }
      for (int j = lanes >> 1; j; j >>= 1)
        contribution += __shfl_down_sync(mask, contribution, j, lanes);
      if (line)
        continue;
      // Form the coefficient just once per successor. An overflowing
      // path count makes this nonfinite, including 0*inf at leaves.
      contribution *= sigma[v];
      // No predecessor needs both numbers. Reuse the count buffer.
      sigma[v] = (1. + contribution) / sigma[v];
      add_score(scores + v, contribution + endpoints);
    }
    __syncthreads();
  }
}
