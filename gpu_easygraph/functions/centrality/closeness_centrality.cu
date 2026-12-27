#include "closeness_centrality.cuh"
#include "source_rows.cuh"

namespace gpu_easygraph {

int cuda_closeness_centrality(const int *V, const int *E, const double *W,
                              const int *sources, int len_V, int len_E,
                              int len_sources, int warp_size, bool unweighted,
                              double *output, double *kernel_seconds) {
  return local_paths::run<false>(V, E, W, sources, len_V, len_E, len_sources,
                                 warp_size, 0, unweighted, 1., output,
                                 kernel_seconds);
}

} // namespace gpu_easygraph
