#pragma once

#include "../../common/common.h"
#include "../../classes/linkgraph.h"

struct Graph;
bool connected_for_paths(const Graph& graph);
py::dict bfs_distances(py::object G, py::object source, py::object target);
py::object plain_bfs(py::object G, py::object source);
py::object connected_component_undirected(py::object G);
py::object connected_component_directed(py::object G);
py::object _connected_components_gpu_native(py::object G, py::object directed);
py::object _connected_components_gpu_native_dense(py::object G, py::object directed);
py::object _connected_components_gpu_native_sets(py::object G, py::object directed);
