#include "betweenness_centrality.cuh"
#include "source_rows.cuh"

namespace gpu_easygraph {

int cuda_betweenness_centrality(const int *V, const int *E, const double *W,
                                const int *sources, int len_V, int len_E,
                                int len_sources, int warp_size, int is_directed,
                                int normalized, int endpoints, bool unweighted,
                                double *output, double *kernel_seconds) {
  double scale = 1.;
  if (normalized && len_V > (endpoints ? 1 : 2))
    scale = 1. / ((endpoints ? double(len_V) : len_V - 2.) * (len_V - 1.));
  if (!normalized && !is_directed)
    scale = 0.5;
  return local_paths::run<true>(V, E, W, sources, len_V, len_E, len_sources,
                                warp_size, endpoints, unweighted, scale, output,
                                kernel_seconds);
}

} // namespace gpu_easygraph
