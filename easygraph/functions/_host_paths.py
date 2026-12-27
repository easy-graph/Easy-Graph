"""One immutable CPU layout for path queries and centrality."""
from collections import namedtuple


_VIEW = "__eggpu_cpu_centrality"
_NO_TOPOLOGY = "__eggpu_cpu_no_topology"
_Layout = namedtuple("_Layout", "generation weight index view labels")


class _Positions:
    """Identity for checked 0..n-1 labels. Preserve dict semantics for aliases."""

    def __init__(self, labels):
        self.labels = labels
        self.mapping = None

    def __getitem__(self, key):
        if type(key) is int and 0 <= key < len(self.labels):
            return key
        if self.mapping is None:
            self.mapping = dict(zip(self.labels, self.labels))
        return self.mapping[key]


def _snapshot(graph, weight, *, create=True, topology_only=False):
    """Share one checked CSR view between centrality and path queries."""
    from easygraph.classes.directed_graph import DiGraph
    from easygraph.classes.graph import Graph
    from easygraph.classes.graph import _CacheAwareEdgeAttrDict

    if (
        type(graph) not in (Graph, DiGraph)
        or graph.edge_attr_dict_factory is not dict
        or (weight is not None and type(weight) is not str)
    ):
        return None
    from easygraph.classes._native_graphs import _cpp

    build = getattr(_cpp, "_graph_centrality_view", None)
    if build is None:
        return None
    generation = graph._mutation_generation
    cached = graph.cache.get(_VIEW)
    fresh = cached is not None and cached.generation == generation
    if fresh and (topology_only or cached.weight == weight):
        return cached
    if not create or (weight is None and graph.cache.get(_NO_TOPOLOGY) == generation):
        return None
    rows = graph.adj
    labels = cached.labels if fresh else tuple(graph)
    index = cached.index if fresh else None
    numbered = getattr(_cpp, "_graph_numbered_rows", None)
    args = weight, _CacheAwareEdgeAttrDict, graph.is_directed()
    view = None
    tried = False
    if numbered is not None and not isinstance(index, dict):
        view = numbered(rows, labels, *args)
        tried = True
        if view is not None and index is None:
            index = _Positions(labels)
    if view is None and not isinstance(index, _Positions):
        if index is None:
            index = dict(zip(labels, range(len(labels))))
        view = build(rows, index, *args)
        tried = True
    if view is None:
        # Unsupported labels need no further topology probes until an edit.
        # A weighted view can still succeed and serve subsequent BFS calls.
        if tried and weight is None and generation == graph._mutation_generation:
            graph.cache[_NO_TOPOLOGY] = generation
        return None
    if generation != graph._mutation_generation:
        raise RuntimeError("Graph changed while preparing a CPU view")
    graph.cache[_VIEW] = saved = _Layout(generation, weight, index, view, labels)
    return saved


def ordered_hops(graph, source):
    """Reuse the current layout, including one built for a weighted search."""
    saved = _snapshot(graph, None, topology_only=True)
    if saved is None:
        return None
    if not hasattr(saved.view, "ordered_hops"):
        return None
    result = saved.view.ordered_hops(saved.labels, saved.index[source], source)
    if saved.generation != graph._mutation_generation:
        raise RuntimeError("Graph changed during BFS")
    return result


def ordered_lengths(graph, weight, source, target):
    saved = _snapshot(graph, weight, create=target is None)
    if saved is None:
        return None
    stop = -1 if target is None else saved.index[target]
    start = saved.index[source]
    query = getattr(saved.view, "ordered_lengths_from", None)
    if query is not None:
        result = query(saved.labels, start, stop, source)
    elif saved.labels[start] is source:
        result = saved.view.ordered_lengths(saved.labels, start, stop)
    else:
        return None
    if saved.generation != graph._mutation_generation:
        raise RuntimeError("Graph changed during shortest path execution")
    return result
