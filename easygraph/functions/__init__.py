"""Resolve the requested algorithm family before loading the full namespace."""

from importlib import import_module as _import_module


_CYCLE_RATIO_EXPORTS = (
    "my_all_shortest_paths",
    "getandJudgeSimpleCircle",
    "getSmallestCycles",
    "StatisticsAndCalculateIndicators",
    "cycle_ratio_centrality",
)

_FAMILIES = {
    "basic": ("average_clustering", "average_degree", "clustering", "predecessor"),
    "centrality": (
        "pagerank",
        "betweenness_centrality",
        "closeness_centrality",
        "ego_betweenness",
        "flowbetweenness_centrality",
        "eigenvector_centrality",
        "katz_centrality",
        "laplacian",
        "degree_centrality",
        "in_degree_centrality",
        "out_degree_centrality",
    ),
    "community": (
        "ego_graph",
        "louvain_communities",
        "louvain_partitions",
        "modularity",
        "greedy_modularity_communities",
        "enumerate_subgraph",
        "random_enumerate_subgraph",
        "LPA",
        "SLPA",
        "HANP",
        "BMLPA",
        "hierarchical_degree_communities",
    ),
    "components": (
        "is_connected",
        "connected_component_of_node",
        "number_connected_components",
        "connected_components",
        "weakly_connected_components",
        "strongly_connected_components",
    ),
    "core": ("k_core",),
    "graph_generator": ("path_graph", "complete_graph", "empty_graph"),
    "hypergraph.centrality.cycle_ratio": _CYCLE_RATIO_EXPORTS,
    "isolate": ("is_isolate", "isolates", "number_of_isolates"),
    "path": (
        "Dijkstra",
        "BellmanFord",
        "Spfa",
        "Floyd",
        "Prim",
        "Kruskal",
        "diameter",
        "eccentricity",
        "average_shortest_path_length",
        "single_source_bellman_ford",
        "bridges",
        "has_bridges",
        "bfs",
        "BFS",
        "single_source_bfs",
        "multi_source_bfs",
        "single_source_dijkstra",
        "multi_source_dijkstra",
        "multi_source_bellman_ford",
        "minimum_spanning_tree",
    ),
    "structural_holes": ("effective_size", "efficiency", "constraint", "hierarchy"),
}
_FAMILY = {name: key for key, names in _FAMILIES.items() for name in names}


_published = set()


def _publish(module):
    if module in _published:
        return
    values = _import_module(module, __name__)
    globals().update({k: v for k, v in vars(values).items() if not k.startswith("_")})
    # importlib binds the child module before the exports have been copied.
    _published.add(module)


def _primitive(name):
    """Return an ordinary graph export without importing optional applications."""
    if name not in globals():
        family = _FAMILY.get(name)
        if family:
            module = _import_module("." + family, __name__)
            globals()[name] = getattr(module, name)
        else:
            _publish("._primitives")
    return globals().get(name)


def __getattr__(name):
    if name.startswith("__") and name != "__all__":
        raise AttributeError(name)
    if name == "centrality":
        return _import_module(".centrality", __name__)
    _primitive(name)
    if name in globals():
        return globals()[name]
    _publish("._exports")

    if name == "__all__":
        return [key for key in globals() if not key.startswith("_")]
    if name in globals():
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__getattr__("__all__")))
