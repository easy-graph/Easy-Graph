#pragma once

#include "../common/common.h"

void bind_egmgpu_partitioned_pagerank(py::module_& module);

#ifdef EASYGRAPH_ENABLE_GPU
void clear_egmgpu_pagerank_host_cache();
#endif
