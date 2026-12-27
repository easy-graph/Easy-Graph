from math import inf

import easygraph as eg

from easygraph.functions.path.path import _bellman_ford
from easygraph.functions.path.path import _dijkstra_cpu
from easygraph.functions.path.path import _distance_total
from easygraph.functions.path.path import _FloatSum
from easygraph.functions.path.path import _floyd_rows
from easygraph.functions.path.path import _native_weighted_path
from easygraph.functions.path.path import _path_costs
from easygraph.functions.path.path import _relax_distances
from easygraph.functions.path.path import _signed_total


__all__ = ["average_shortest_path_length"]


def _weighted_totals(G, weight, method):
    if method == "floyd-warshall":
        _, rows, checked = _floyd_rows(G, weight)
        yield from map(_signed_total if checked else _distance_total, rows)
        return

    # One callback evaluation per arc, including when a long path overflows.
    prepared = _path_costs(G, G.adj, weight) if callable(weight) else None
    for source in G:
        if method == "bellman-ford":
            yield _bellman_ford(G, source, weight, total=True, prepared=prepared)
            continue
        row = (
            eg.Dijkstra(G, source, weight=weight)
            if prepared is None
            else _dijkstra_cpu(G, source, weight, prepared=prepared)
        )
        total = _distance_total(row.values())
        if total == inf:
            # All weights were finite. Recompute only a row whose shortest
            # path exceeded the float range, keeping the original edge costs.
            row = {source: 0}
            costs = prepared[0] if prepared is not None else None
            _relax_distances(G.adj, row, weight, costs, exact=True)
            total = _signed_total(row.values())
        yield total


def average_shortest_path_length(G, weight=None, method=None):
    r"""Returns the average shortest path length.

    The average shortest path length is

    .. math::

       a =\sum_{\substack{s,t \in V \\ s\neq t}} \frac{d(s, t)}{n(n-1)}

    where `V` is the set of nodes in `G`,
    `d(s, t)` is the shortest path from `s` to `t`,
    and `n` is the number of nodes in `G`.

    .. versionchanged:: 3.0
       An exception is raised for directed graphs that are not strongly
       connected.

    Parameters
    ----------
    G : EasyGraph graph

    weight : None, string or function, optional (default = None)
        If None, every edge has weight/distance/cost 1.
        If a string, use this edge attribute as the edge weight.
        Any edge attribute not present defaults to 1.
        If this is a function, the weight of an edge is the value
        returned by the function. The function must accept exactly
        three positional arguments: the two endpoints of an edge and
        the dictionary of edge attributes for that edge.
        The function must return a number. Each traversal direction is
        evaluated once per call, using a copy of the edge attributes.

    method : string, optional (default = 'unweighted' or 'dijkstra')
        The algorithm to use to compute the path lengths.
        Supported options are 'unweighted', 'dijkstra', 'bellman-ford'
        and 'floyd-warshall'. 'unweighted' ignores `weight`.
        'single_source_bfs' is an alias for 'unweighted'. 'Floyed', 'Floyd'
        and 'floyd-warshall-numpy' use the same Floyd-Warshall implementation.
        Other method values produce a ValueError.
        The default method is 'unweighted' if `weight` is None,
        otherwise the default method is 'dijkstra'.

    Raises
    ------
    EasyGraphPointlessConcept
        If `G` is the null graph (that is, the graph on zero nodes).

    EasyGraphError
        If `G` is not connected (or not strongly connected, in the case
        of a directed graph).

    ValueError
        If `method` is not among the supported options.

    Examples
    --------
    >>> G = eg.path_graph(5)
    >>> eg.average_shortest_path_length(G)
    2.0

    For disconnected graphs, you can compute the average shortest path
    length for each component

    >>> G = eg.Graph([(1, 2), (3, 4)])
    >>> for C in (G.subgraph(c).copy() for c in eg.connected_components(G)):
    ...     print(eg.average_shortest_path_length(C))
    1.0
    1.0

    """
    if method is None:
        method = "unweighted" if weight is None else "dijkstra"
    if method == "single_source_bfs":
        method = "unweighted"
    elif method in ("Floyed", "Floyd", "floyd-warshall-numpy"):
        method = "floyd-warshall"
    if method not in ("unweighted", "dijkstra", "bellman-ford", "floyd-warshall"):
        raise ValueError(f"method not supported: {method}")

    n = len(G)
    # For the special case of the null graph, raise an exception, since
    # there are no paths in the null graph.
    if n == 0:
        msg = (
            "the null graph has no paths, thus there is no average shortest path length"
        )
        raise eg.EasyGraphPointlessConcept(msg)
    # For the special case of the trivial graph, return zero immediately.
    if n == 1:
        return 0

    if method == "unweighted":
        weight = None
    if weight is None or isinstance(weight, str) or callable(weight):
        native = _native_weighted_path(
            G, weight, "cpp_average_shortest_path_length", callbacks=True
        )
        if native is not None:
            return native(G, weight, method)

    if G.is_directed():
        if len(next(iter(eg.strongly_connected_components(G)))) != n:
            raise eg.EasyGraphError("Graph is not strongly connected.")
    elif not eg.is_connected(G):
        raise eg.EasyGraphError("Graph is not connected.")
    if callable(weight):
        callback = weight
        generation = getattr(G, "_mutation_generation", None)

        def weight(u, v, data):
            cost = callback(u, v, dict(data))
            if getattr(G, "_mutation_generation", None) != generation:
                raise RuntimeError("Graph changed while evaluating edge weights")
            return cost

    pairs = n * (n - 1)
    if (
        weight is not None
        and not G.is_multigraph()
        and not getattr(G, "_compact_csr", False)
    ):
        # Preserve low bits through cancellation and divide before rounding
        # totals which may exceed the range of a single float.
        total = _signed_total(_weighted_totals(G, weight, method))
        if type(total) is _FloatSum:
            try:
                return float(total / pairs)
            except OverflowError:
                return inf
        return total / pairs

    if method == "floyd-warshall":
        rows = eg.Floyd(G, weight=weight).values()
    elif method == "unweighted":
        rows = (eg.single_source_bfs(G, u) for u in G)
    else:
        search = eg.Dijkstra if method == "dijkstra" else eg.BellmanFord
        rows = (search(G, u, weight=weight) for u in G)
    return sum(d for row in rows for d in row.values()) / pairs
