"""A generation-bound mutual-tie view for ordinary EasyGraph objects.

The optional native extension reads only standard graph rows with positive
weights. Other inputs retain their public Python behavior. A single cached
view can serve CPU evaluation and upload to multiple CUDA devices.
"""


def mutual_view(graph, weight, *, labels=None, index=None):
    from easygraph.classes.directed_graph import DiGraph
    from easygraph.classes.graph import Graph
    from easygraph.classes.graph import _CacheAwareEdgeAttrDict

    if (
        type(graph) not in (Graph, DiGraph)
        or (weight is not None and type(weight) is not str)
        or graph.edge_attr_dict_factory is not dict
    ):
        return None
    from easygraph.classes._native_graphs import _cpp

    build = getattr(_cpp, "_graph_mutual_view", None)
    if build is None:
        return None
    rows = graph.adj
    generation = graph._mutation_generation
    key = "__eggpu_mutual"
    cached = graph.cache.get(key)
    if cached is not None and cached[:2] == (generation, weight):
        return cached
    if labels is None:
        labels = tuple(graph)
        index = dict(zip(labels, range(len(labels))))
    view = build(rows, index, weight, _CacheAwareEdgeAttrDict, graph.is_directed())
    if generation != graph._mutation_generation:
        raise RuntimeError("Graph changed while building the structural-hole view")
    if view is None:
        return None
    graph.cache[key] = generation, weight, labels, index, view
    return graph.cache[key]


def scores(graph, names, nodes, weight, workers=None, *, matrix=False):
    # Respect explicit worker requests. Do not scan a whole graph for a
    # small subset unless the requested adjacency is already prepared.
    from easygraph.functions.centrality._host import worker_limit

    workers = worker_limit(workers)
    if len(graph) < 24:
        return None
    if nodes is not None and (
        type(nodes) not in (list, tuple, range)
        or (
            len(nodes) * 32 < len(graph)
            and "__eggpu_mutual" not in getattr(graph, "cache", {})
        )
    ):
        return None
    cached = mutual_view(graph, weight)
    if cached is None:
        return None
    generation, _, labels, index, view = cached
    if nodes is None:
        ids = None
    else:
        labels = tuple(dict.fromkeys(nodes))
        ids = [index[v] for v in labels]
    values = view.scores(names, ids, workers or 1)
    if generation != graph._mutation_generation:
        raise RuntimeError("Graph changed during structural-hole evaluation")
    if matrix:
        return values
    from easygraph.gpu._prepared_graph import result_mapping

    return {name: result_mapping(labels, data) for name, data in zip(names, values)}
