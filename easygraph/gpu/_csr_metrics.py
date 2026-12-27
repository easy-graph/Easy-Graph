"""CPU references and occasional endpoint views for compact graph workloads.

The row adapter creates transient mappings only for the requested vertices.
This keeps the CPU-only installation and unsupported CUDA cases usable without
converting a compact input to a full Python graph.
"""

from bisect import bisect_left
from collections.abc import KeysView
from collections.abc import Mapping
from itertools import chain
from operator import index

import numpy as np

from ._operations import EGO_NAMES
from ._operations import ego_names
from ._prepared_graph import _native
from ._prepared_graph import result_mapping


def endpoints(graph):
    """Return one ordered pair per edge plus positions of its attributes."""
    v = graph._col
    u = np.repeat(np.arange(len(graph), dtype=np.int32), np.diff(graph._row))
    if graph.is_directed():
        return u.astype(np.int64), v.astype(np.int64), slice(None)
    pos = np.flatnonzero(u <= v)
    return u[pos].astype(np.int64), v[pos].astype(np.int64), pos


def clustering_projection(graph, weight):
    """Symmetric strengths and structural denominators for CPU and CUDA."""
    from scipy.sparse import csr_matrix

    ptr, col, costs = graph._csr(weight)
    weighted = weight is not None and graph._weight is not None
    if weighted:
        # Include loops in the global weight scale, then remove them from degrees.
        data = np.divide(costs, costs.max(initial=0) or 1, dtype=np.float64)
        np.cbrt(data, out=data)
    else:
        data = np.broadcast_to(np.uint8(1), col.shape)
    shape = (len(graph), len(graph))
    if graph._loop_count:
        src = np.repeat(np.arange(len(graph), dtype=np.int32), np.diff(ptr))
        keep = src != col
        clean = csr_matrix((data[keep], (src[keep], col[keep])), shape=shape)
        ptr, col, data = clean.indptr, clean.indices, clean.data
        del src, keep, clean
    degree = np.diff(ptr).astype(np.float64)
    if not graph.is_directed():
        return ptr, col, data if weighted else None, degree * (degree - 1)

    if weighted and not data.all():
        # The real part carries strength, the imaginary part counts incidences.
        # Sparse addition would otherwise drop zero-weight edges entirely.
        data = data.astype(np.complex128)
        data.imag = 1
    a = csr_matrix((data, col, ptr), shape=shape)
    b = a.T.tocsr()
    degree += np.diff(b.indptr)
    view = a + b
    del a, b, data
    view.sort_indices()

    reciprocal = degree - np.diff(view.indptr)
    denom = 2 * (degree * (degree - 1) - 2 * reciprocal)
    strength = np.ascontiguousarray(view.data.real, dtype=np.float64)
    return view.indptr, view.indices, strength, denom


def _clustering(graph, params, dense):
    run = getattr(_native(), "_graph_clustering_csr", None)
    if (
        run is None
        or params.get("nodes") is not None
        or (params.get("n_workers") or 1) > 1
    ):
        return None
    generation = graph._mutation_generation
    ptr, col, strengths, denom = clustering_projection(graph, params.get("weight"))
    if ptr.dtype != np.int32:
        return None
    values = run(ptr, col, strengths, denom)
    if graph._mutation_generation != generation:
        raise RuntimeError("Graph changed during clustering")
    return values if dense else result_mapping(graph.nodes, values)


def forest_graph(graph, u, v, selected, positions):
    from easygraph.classes.graph import Graph

    result = Graph()
    result.add_nodes_from(graph)
    if graph._weight is None:
        result.add_edges_from((int(u[i]), int(v[i])) for i in selected)
    else:
        attrs = graph._weight[positions[selected]]
        result.add_edges_from(
            (int(u[i]), int(v[i]), {"weight": w})
            for i, w in zip(selected, memoryview(attrs))
        )
    return result


def _forest(graph, params, dense):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree

    from ._cooperative_topology import _forest_prim

    algorithm = params.get("algorithm", "kruskal")
    if algorithm not in {"kruskal", "prim", "boruvka", "borůvka"}:
        raise ValueError(f"{algorithm} is not a valid choice for an algorithm.")
    u, v, positions = endpoints(graph)
    valid = np.flatnonzero(u != v)
    if params.get("weight", "weight") is not None and graph._weight is not None:
        valid = valid[np.argsort(graph._weight[positions[valid]], kind="stable")]
    # Positive unique ranks preserve zero-cost edges in SciPy and break equal
    # weights by CSR order, the same total order used on the device.
    ranked = csr_matrix(
        (np.arange(1, len(valid) + 1, dtype=np.float64), (u[valid], v[valid])),
        shape=(len(graph), len(graph)),
    )
    chosen = minimum_spanning_tree(ranked).data.astype(np.int64) - 1
    if algorithm == "prim":
        selected = _forest_prim(len(graph), u, v, valid, chosen)
    else:
        selected = valid[np.sort(chosen)]
    if dense:
        return np.column_stack((u[selected], v[selected]))
    return forest_graph(graph, u, v, selected, positions)


class _Neighbors(KeysView):
    def __and__(self, other):
        # The default KeysView scans the entire right-hand set even when
        # closing a triangle between a leaf and a hub.
        if isinstance(other, _Neighbors):
            short, long = (self, other) if len(self) < len(other) else (other, self)
            return {v for v in short if v in long}
        if isinstance(other, set) and len(other) > len(self):
            return other.intersection(self)
        return super().__and__(other)


class _Row(Mapping):
    def __init__(self, ids, weights, key="weight", ordered=True):
        self.ids = memoryview(ids)
        self.weights = None if weights is None else memoryview(weights)
        self.key = key
        self.ordered = ordered

    def __len__(self):
        return len(self.ids)

    def __iter__(self):
        return iter(self.ids)

    def keys(self):
        return _Neighbors(self)

    def items(self):
        if self.weights is None:
            return ((v, {}) for v in self.ids)
        return ((v, {self.key: w}) for v, w in zip(self.ids, self.weights))

    def _position(self, key):
        if type(key) is not int:
            # Match the graph's index before comparing with a row. NumPy
            # arrays can yield vector comparisons or mimic a scalar ID.
            try:
                hash(key)
                key = index(key)
            except TypeError:
                return -1
        if self.ordered:
            j = bisect_left(self.ids, key)
            return j if j < len(self.ids) and self.ids[j] == key else -1
        # Bulk input preserves the original order for BFS tie breaking.
        return next((j for j, v in enumerate(self.ids) if v == key), -1)

    def __contains__(self, key):
        return self._position(key) >= 0

    def __getitem__(self, key):
        j = self._position(key)
        if j < 0:
            raise KeyError(key)
        return {} if self.weights is None else {self.key: self.weights[j]}


class _Rows(Mapping):
    def __init__(self, graph, reverse=False, *, weighted=True):
        self.graph = graph
        weight = "weight" if weighted and graph._weight is not None else None
        self.ptr, self.col, values = graph._csr(weight, reverse=reverse)
        self.weights = values if weight else None

    def __len__(self):
        return len(self.graph)

    def __iter__(self):
        return iter(self.graph)

    def __getitem__(self, key):
        u = self.graph._index[key]
        piece = slice(self.ptr[u], self.ptr[u + 1])
        return _Row(
            self.col[piece], None if self.weights is None else self.weights[piece]
        )


def component_count(labels):
    """Count representative positions, with bounded scratch on the NumPy path."""
    import sys

    summarize = getattr(sys.modules.get("cpp_easygraph"), "_graph_result_summary", None)
    if summarize is not None and type(labels) is np.ndarray:
        value = summarize(labels, True)
        if value is not None:
            return int(value)
    block, n = 1 << 18, len(labels)
    dtype = np.int32 if n < 1 << 31 and labels.dtype == np.int32 else np.int64
    return sum(
        np.count_nonzero(
            labels[i : i + block] == np.arange(i, min(n, i + block), dtype=dtype)
        )
        for i in range(0, n, block)
    )


# Bound the temporary conversion to the result dtype. A full uint8
# column can otherwise expand eightfold even for a small result.
_DEGREE_BLOCK = 1 << 18


def _out_sums(row, weights, result):
    start, n = 0, len(result)
    if weights.dtype == np.uint8 and len(weights) >= _DEGREE_BLOCK:
        strengths = getattr(_native(), "_graph_byte_strengths", None)
        if strengths is not None:
            # The byte-cost PageRank helper already sums CSR rows directly.
            # Its FP64 totals are exact for any int32-sized row of byte costs.
            while start < n:
                end = min(start + _DEGREE_BLOCK, n)
                sums = strengths(row, weights, np.arange(start, end, dtype=np.int32))
                if sums is None:
                    break
                result[start:end] = sums
                start = end
    while start < n:
        base = int(row[start])
        end = min(start + _DEGREE_BLOCK, n)
        if row[end] - base > _DEGREE_BLOCK:
            limit = row.dtype.type(base + _DEGREE_BLOCK)
            end = int(row.searchsorted(limit, side="right")) - 1
        if end == start:
            # A single hub is larger than the block. sum uses a buffered
            # reduction, so it can consume the original row without a copy.
            result[start] = weights[base : row[start + 1]].sum(dtype=result.dtype)
            start += 1
            continue
        # reduceat assigns an edge to an empty row. Skip these rows.
        starts = row[start:end]
        used = starts != row[start + 1 : end + 1]
        result[start:end][used] = np.add.reduceat(
            weights[base : row[end]], starts[used] - base, dtype=result.dtype
        )
        start = end


def _in_sums(col, weights, result):
    if weights is None or weights.dtype == result.dtype:
        np.add.at(result, col, 1 if weights is None else weights)
        return
    # Match dtypes once per block so add.at need not cast every edge.
    for start in range(0, len(col), _DEGREE_BLOCK):
        edges = slice(start, start + _DEGREE_BLOCK)
        np.add.at(result, col[edges], weights[edges].astype(result.dtype))


def degree_values(graph, weight, incoming, outgoing):
    """Sum rows and columns without constructing Python adjacency dictionaries."""
    n = len(graph)
    row, col = graph._row, graph._col
    weights = graph._weight if weight == "weight" else None
    # CSR validation bounds all integer costs below 2**53. Keep sums
    # integral when combining a uint64 diagonal with signed degree counts.
    if weights is not None and weights.dtype == np.uint64:
        weights = weights.view(np.int64)
    dtype = (
        np.float64 if weights is not None and weights.dtype.kind == "f" else np.int64
    )
    if not graph.is_directed():
        incoming, outgoing = False, True
    result = np.zeros(n, dtype=dtype)
    if outgoing and len(col):
        if weights is None:
            np.subtract(row[1:], row[:-1], out=result)
        else:
            _out_sums(row, weights, result)
        if not graph.is_directed() and graph._loop_count:
            from ._compact import _diagonal

            result += _diagonal(row, col, weights)
    if incoming and len(col):
        if weights is None and graph._reverse is not None:
            result += np.diff(graph._reverse[0])
        else:
            # Accumulate directly. Transposing solely for in-degrees can cost
            # more memory than the original graph.
            _in_sums(col, weights, result)
    return result


class _Reference:
    """Read-only subset consumed by the ordinary CPU algorithms."""

    cflag = False

    def __init__(self, graph, *, incoming_weights=False):
        self._graph = graph
        self._incoming_weights = incoming_weights
        self.index2node = self.nodes = graph.nodes
        self.nbunch_iter = graph.nbunch_iter
        self.is_directed = graph.is_directed
        self.is_multigraph = graph.is_multigraph
        self.number_of_edges = graph.number_of_edges
        self.adj = self._adj = _Rows(graph)
        self._incoming = None

    def __len__(self):
        return len(self._graph)

    def __iter__(self):
        return iter(self.nodes)

    def __contains__(self, node):
        return node in self._graph

    def __getitem__(self, key):
        return self.adj[key]

    @property
    def pred(self):
        if self._incoming is None:
            self._incoming = _Rows(
                self._graph, reverse=True, weighted=self._incoming_weights
            )
        return self._incoming

    _pred = pred

    @property
    def edges(self):
        for u, row in self.adj.items():
            for v, d in row.items():
                if self.is_directed() or v >= u:
                    yield u, v, d

    def all_neighbors(self, u):
        if self.is_directed():
            return chain(self.adj[u], self.pred[u])
        return iter(self.adj[u])

    def degree(self, weight=None):
        return self._graph.degree(weight)


def _ego(graph, op, params, dense):
    import easygraph as eg

    weight = params.get("weight")
    fused = op == "ego_metrics"
    names = ego_names(params.get("metrics")) if fused else (op,)
    nodes = params.get("nodes")
    labels = graph.nodes if nodes is None else tuple(dict.fromkeys(nodes))
    build = getattr(_native(), "_graph_mutual_csr", None)
    rows = None
    if build is not None:
        rows = build(
            graph._row,
            graph._col,
            graph._weight if weight else None,
            graph.is_directed(),
        )
    if rows is not None:
        ids = None if nodes is None else [graph._index[u] for u in labels]
        values = rows.scores(names, ids, params.get("n_workers") or 1)
        if dense:
            return values if fused else values[0]
        result = {name: result_mapping(labels, row) for name, row in zip(names, values)}
    else:
        ref = _Reference(graph)
        if dense:
            values = np.empty((len(names), len(labels)))
            result = dict(zip(names, values))
        else:
            result = {name: {} for name in names}
        simple = (
            weight is None and params.get("n_workers") is None and not ref.is_directed()
        )
        if simple and ("effective_size" in names or "efficiency" in names):
            from easygraph.functions.structural_holes.evaluation import _unweighted_size

            # A loop is one neighbor in the shared-tie count, two in degree.
            sizes = result.get("effective_size")
            efficiency = result.get("efficiency")
            for i, u in enumerate(labels):
                size = _unweighted_size(ref, u)
                pos = i if dense else u
                if sizes is not None:
                    sizes[pos] = size
                if efficiency is not None:
                    row = ref[u]
                    degree = len(row) + (u in row)
                    efficiency[pos] = size / degree if degree else np.nan
        for name in names:
            if simple and name in ("effective_size", "efficiency"):
                continue
            scores = getattr(eg, name)(
                ref, nodes=labels, weight=weight, n_workers=params.get("n_workers")
            )
            if dense:
                for j, u in enumerate(labels):
                    result[name][j] = scores[u]
                del scores
            else:
                result[name] = scores
        if dense:
            return values if fused else values[0]
    return result if fused else result[op]


def host_metrics(graph, op, params, dense):
    import easygraph as eg

    from easygraph._gpu_context import call_without_gpu

    if op == "lcc":
        result = _clustering(graph, params, dense)
        if result is not None:
            return result
    if op == "kcore":
        run = getattr(_native(), "_graph_core_csr", None)
        if run is not None:
            back, src = (
                graph._csr(None, True)[:2] if graph.is_directed() else (None, None)
            )
            result = run(graph._row, graph._col, back, src)
            return result if dense else result.tolist()
    if op == "mst":
        return _forest(graph, params, dense)
    if op == "ego_metrics" or op in EGO_NAMES:
        return call_without_gpu(lambda: _ego(graph, op, params, dense))
    # Directed clustering reads the attributes of both orientations.
    # Other traversals need only incoming endpoints.
    ref = _Reference(
        graph, incoming_weights=op == "lcc" and params.get("weight") is not None
    )
    fn = {"kcore": eg.k_core, "bc": eg.betweenness_centrality, "lcc": eg.clustering}[op]
    return call_without_gpu(lambda: fn(ref, **params))
