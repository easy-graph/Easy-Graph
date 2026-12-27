"""Eccentricities and diameters for nonnegative shortest-path distances."""

from collections.abc import Mapping
from math import isfinite

import easygraph as eg

from easygraph.functions._node_checks import check_sources as _check_sources
from easygraph.functions.path.path import _native_weighted_path


__all__ = ["diameter", "eccentricity"]


def _disconnected(G):
    if G.is_directed():
        return eg.EasyGraphError(
            "Found infinite path length because the digraph is not strongly connected"
        )
    return eg.EasyGraphError(
        "Found infinite path length because the graph is not connected"
    )


def _from_distances(G, v, sp):
    if not isinstance(sp, Mapping):
        raise eg.EasyGraphError("Expected a mapping of distances by source in sp.")
    result = {}
    for node in G.nbunch_iter(v):
        if node not in sp:
            raise eg.EasyGraphError(f"No distances in sp for node {node!r}.")
        row = sp[node]
        if not isinstance(row, Mapping):
            raise eg.EasyGraphError(
                f"Expected a mapping of distances for node {node!r}."
            )
        if len(row) != len(G):
            raise _disconnected(G)
        if any(label not in G for label in row):
            raise eg.EasyGraphError(f"Unexpected target in sp for node {node!r}.")
        if not all(isfinite(d) for d in row.values()):
            raise _disconnected(G)
        result[node] = max(row.values())
    return result[v] if v in G else result


@_check_sources
def eccentricity(G, v=None, sp=None, weight="weight"):
    """Return the largest shortest-path distance from each requested vertex.

    A single vertex returns a number. An iterable selects a mapping of
    vertices to scores. Pass ``weight=None`` to count hops. Otherwise
    edges without the requested weight attribute have length one.
    A supplied mapping of distances ``sp[source][target]`` takes precedence.
    Every requested vertex must be able to reach the entire graph.

    >>> G = eg.Graph([(1, 2), (1, 3), (1, 4), (3, 4), (3, 5), (4, 5)])
    >>> eg.eccentricity(G, v=[1, 5])
    {1: 2, 5: 3}
    """
    if sp is not None:
        return _from_distances(G, v, sp)
    native = _native_weighted_path(G, weight, "cpp_eccentricity")
    if native is not None:
        return native(G, v, sp, weight)

    # A full unweighted search does not need a priority queue per vertex.
    if (
        v is None
        and weight is not None
        and not callable(weight)
        and not G.is_multigraph()
    ):
        if all(d.get(weight, 1) == 1 for row in G.adj.values() for d in row.values()):
            weight = None
    result = {}
    for node in G.nbunch_iter(v):
        row = eg.single_source_dijkstra(G, node, weight=weight)
        if len(row) != len(G):
            raise _disconnected(G)
        result[node] = max(row.values())
    return result[v] if v in G else result


def diameter(G, e=None, weight="weight"):
    """Return the maximum eccentricity, optionally using precomputed values.

    Set ``weight=None`` for a hop count. Otherwise missing weights default
    to one. A supplied mapping ``e`` takes precedence over ``weight``.

    >>> G = eg.Graph([(1, 2), (1, 3), (1, 4), (3, 4), (3, 5), (4, 5)])
    >>> eg.diameter(G)
    3
    """
    if e is None:
        # A connected undirected graph with n - 1 edges is a tree. Its
        # longest path can be found with two sweeps, also for zero costs.
        if (
            not G.is_directed()
            and not G.is_multigraph()
            and not callable(weight)  # Opposite traversal costs may differ.
            and G.number_of_edges() == len(G) - 1
        ):
            row = eg.single_source_dijkstra(G, next(iter(G)), weight=weight)
            if len(row) != len(G):
                raise _disconnected(G)
            end = max(row, key=row.__getitem__)
            return eccentricity(G, end, weight=weight)
        e = eccentricity(G, weight=weight)
    if not e:
        import warnings

        warnings.warn("No eccentricities for diameter. Returning NaN.", stacklevel=2)
        return float("nan")
    return max(e.values())
