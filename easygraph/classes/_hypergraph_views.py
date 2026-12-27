"""Derive sparse hypergraph views in the public group and edge order."""

from itertools import chain
from operator import index

import numpy as np

from scipy.sparse import csc_matrix
from scipy.sparse import csr_array
from scipy.sparse import triu

from easygraph.utils.exception import EasyGraphError
from easygraph.utils.sparse import _sorted_coo


def members(edges, size):
    """Validate the entire batch before updating membership or clearing caches."""
    if not len(edges):
        return []
    if np.isscalar(edges[0]):
        edges = (edges,)
    result = []
    for edge in edges:
        try:
            ids = tuple(sorted(set(map(index, edge))))
        except TypeError:
            raise EasyGraphError("Hypergraph node IDs must be integers") from None
        if ids and (ids[0] < 0 or ids[-1] >= size):
            raise EasyGraphError(f"Hyperedge contains a node outside [0, {size})")
        result.append(ids)
    return result


def incidence(graph, group=None):
    """Build directly from canonical membership. Never densify the matrix."""
    groups = graph._raw_groups
    names = graph.group_names if group is None else (group,)
    count = sum(len(groups[name]) for name in names)

    def columns():
        return (code[0] for name in names for code in groups[name])

    indptr = np.empty(count + 1, dtype=np.int64)
    indptr[0] = 0
    indptr[1:] = np.fromiter(map(len, columns()), dtype=np.int64, count=count)
    np.cumsum(indptr, out=indptr)
    total = int(indptr[-1])
    rows = np.fromiter(chain.from_iterable(columns()), dtype=np.int64, count=total)
    if total and (rows.min() < 0 or rows.max() >= graph.num_v):
        raise EasyGraphError("Hyperedge contains an invalid node")
    view = csc_matrix(
        (np.ones(total, dtype=np.int64), rows, indptr), shape=(graph.num_v, count)
    ).tocsr()
    # Also accept older saved hypergraphs with repeated members.
    if not view.has_canonical_format:
        view.sum_duplicates()
        view.data.fill(1)
    return view


def tensor(matrix, device):
    """The input has unique sorted columns. Its COO coordinates are canonical."""
    import torch

    n = matrix.shape[0]
    pairs = np.empty((2, matrix.nnz), dtype=np.int64)
    pairs[0] = np.repeat(np.arange(n, dtype=np.int64), np.diff(matrix.indptr))
    pairs[1] = matrix.indices
    return _sorted_coo(
        torch,
        torch.as_tensor(pairs, device=device),
        torch.ones(matrix.nnz, device=device),
        matrix.shape,
    )


def group_cache(graph, group):
    if group is None:
        return graph.cache
    if group not in graph._raw_groups:
        raise EasyGraphError(f"Unknown hyperedge group {group!r}")
    return graph.group_cache[group]


def matrix(graph, group=None):
    cache = group_cache(graph, group)
    if group is None or graph.num_groups == 1:
        return graph.incidence_matrix
    if "incidence_matrix" not in cache:
        cache["incidence_matrix"] = incidence(graph, group)
    return cache["incidence_matrix"]


def degrees(graph, group, vertex):
    h = matrix(graph, group)
    if vertex:
        return np.diff(h.indptr)
    cache = group_cache(graph, group)
    if "edge_counts" not in cache:
        cache["edge_counts"] = np.bincount(h.indices, minlength=h.shape[1])
    return cache["edge_counts"]


def neighbors(graph, pos, group, vertex):
    h = matrix(graph, group)
    bound = h.shape[0 if vertex else 1]
    if not 0 <= pos < bound:
        raise IndexError("Vertex or hyperedge ID out of range")
    if vertex:
        return h.indices[h.indptr[pos] : h.indptr[pos + 1]].tolist()
    edges = graph.e if group is None else graph.e_of_group(group)
    return list(edges[0][pos])


def _key(s, weight):
    s = index(s)
    if s <= 0:
        raise ValueError("s must be a positive integer")
    return s, bool(weight)


def adjacency(graph, s, weight, *, edges):
    """Retain only the most recent projection of each kind."""
    key = _key(s, weight)
    name = "edge_adjacency_matrix" if edges else "adjacency_matrix"
    if graph.cache.get(name + ".options") == key:
        return graph.cache[name]
    h = graph.incidence_matrix
    result = (h.T @ h if edges else h @ h.T).tocsr()
    if result.nnz:
        result.setdiag(0)
        if key[0] > 1:
            result.data[result.data < key[0]] = 0
        result.eliminate_zeros()
        result.sort_indices()
        if not weight:
            result.data.fill(1)
    if edges:
        result = csr_array(result)
    graph.cache[name] = result
    graph.cache[name + ".options"] = key
    return result


def expansion(graph, s, weight, *, edges):
    """Visit a symmetric pair once and include isolated vertices or edges."""
    from easygraph.classes.graph import Graph

    key = _key(s, weight)
    # A line graph is returned as a fresh, independently mutable graph.
    if not edges and graph.cache.get("clique_expansion.options") == key:
        previous = graph.cache["clique_expansion"]
        if previous._mutation_generation == graph.cache["clique_expansion.generation"]:
            return previous
    matrix = adjacency(graph, s, weight, edges=edges)
    pairs = triu(matrix, k=1, format="coo")
    result = Graph()
    result.add_nodes_from(range(matrix.shape[0]))
    u, v = pairs.row.tolist(), pairs.col.tolist()
    if weight:
        result.add_weighted_edges_from(zip(u, v, pairs.data.tolist()))
    else:
        result.add_edges_from(zip(u, v))
    if not edges:
        graph.cache["clique_expansion"] = result
        graph.cache["clique_expansion.options"] = key
        graph.cache["clique_expansion.generation"] = result._mutation_generation
    return result


def neighbors_of_vertex(graph, node):
    """Collect the members of incident edges only, in sorted order."""
    if not 0 <= node < graph.num_v:
        raise EasyGraphError("Unknown vertex")
    if "neighbor" not in graph.cache:
        graph.cache["neighbor"] = {}
    cache = graph.cache["neighbor"]
    if node not in cache:
        row = graph.incidence_matrix.getrow(node)
        if row.nnz == 0:
            return []
        edges = graph.e[0]
        result = set(chain.from_iterable(edges[j] for j in row.indices))
        result.discard(node)
        cache[node] = sorted(result)
    return cache[node].copy()


def _walk_matrix(graph, s, edges):
    """An unweighted 1-walk has exactly two incidence steps per hop."""
    from scipy.sparse import bmat

    s, _ = _key(s, False)
    count = graph.num_e if edges else graph.num_v
    if s != 1:
        return adjacency(graph, s, False, edges=edges), 0, count, 1
    if "bipartite" not in graph.cache:
        h = graph.incidence_matrix.astype(np.int8)
        graph.cache["bipartite"] = bmat([[None, h], [h.T, None]], format="csr")
    return graph.cache["bipartite"], graph.num_v if edges else 0, count, 2


def distance(graph, source, target, s, *, edges):
    """Avoid materializing all vertex pairs for a single-source query."""
    from scipy.sparse.csgraph import dijkstra

    mat, start, count, stride = _walk_matrix(graph, s, edges)
    source = index(source)
    if target is not None:
        target = index(target)
    if not 0 <= source < count or (target is not None and not 0 <= target < count):
        raise EasyGraphError("Unknown source or target")
    if target == source:
        return 0
    values = dijkstra(mat, directed=True, indices=source + start, unweighted=True)[
        start : start + count
    ]
    if target is not None:
        return (
            int(values[target]) // stride
            if np.isfinite(values[target])
            else float("inf")
        )
    return {
        int(i): int(values[i]) // stride for i in np.flatnonzero(np.isfinite(values))
    }


def components(graph, s, edges, return_singletons):
    """Keep only the requested side of a bipartite connected component."""
    from scipy.sparse.csgraph import connected_components

    mat, start, count, _ = _walk_matrix(graph, s, edges)
    labels = connected_components(mat, directed=False)[1][start : start + count]
    groups = {}
    for i, label in enumerate(labels):
        groups.setdefault(label, set()).add(i)
    for component in groups.values():
        if return_singletons or len(component) > 1:
            yield component


def eccentricity(graph, s, edges, source):
    """Use unweighted s-walks, keeping at most one distance row in memory."""
    from scipy.sparse.csgraph import dijkstra

    count = graph.num_e if edges else graph.num_v
    if source is not None:
        try:
            i = index(source)
        except TypeError:
            i = -1
        if not 0 <= i < count:
            from easygraph.functions._node_checks import warn_missing

            warn_missing(source, "Source hyperedge" if edges else "Source node")
            return float("nan")
    matrix, start, count, stride = _walk_matrix(graph, s, edges)

    def longest(i):
        row = dijkstra(matrix, directed=True, indices=start + i, unweighted=True)
        return float(row[start : start + count].max()) / stride

    if source is not None:
        return longest(i)
    if not count:
        return {}
    first = longest(0)
    if np.isinf(first):
        # The projection is undirected. Every vertex misses some component.
        return dict.fromkeys(range(count), first)
    result = {0: first}
    for i in range(1, count):
        result[i] = longest(i)
    return result


def diameter(graph, s, *, edges):
    """Exact diameter via eccentricity bounds, using one source row at a time.

    For any pivot p and any requested vertices u,v the triangle inequality
    gives d(u,v) <= d(u,p)+max_x d(p,x). The maximum is over just the
    requested side of an incidence graph. An opposite-side pivot can
    certify a large single hyperedge in one pass.
    """
    from scipy.sparse.csgraph import dijkstra

    mat, start, count, stride = _walk_matrix(graph, s, edges)
    if not count:
        raise EasyGraphError("Diameter is undefined for an empty projection")
    if count == 1:
        return 0

    def distances(pivot):
        row = dijkstra(mat, directed=True, indices=pivot, unweighted=True)[
            start : start + count
        ]
        if not np.isfinite(row).all():
            raise EasyGraphError(f"Hypergraph is not s-connected. s={s}")
        return row

    lower = 1
    upper = np.full(count, count - 1, dtype=np.int64)
    if stride == 2:
        other = 0 if edges else graph.num_v
        length = mat.shape[0] - count
        if not length:
            raise EasyGraphError(f"Hypergraph is not s-connected. s={s}")
        degree = np.diff(mat.indptr[other : other + length + 1])
        row = distances(other + int(np.argmax(degree)))
        upper = np.minimum(upper, ((row + row.max()) / stride).astype(np.int64))
    # Always inspect a requested vertex, even when the count alone bounds
    # the diameter by one. Two isolated vertices are not connected.
    while True:
        pos = int(np.argmax(upper))
        row = distances(start + pos).astype(np.int64) // stride
        eccentricity = int(row.max())
        lower = max(lower, eccentricity)
        upper = np.minimum(upper, row + eccentricity)
        if upper.max() <= lower:
            return lower
