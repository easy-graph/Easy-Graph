"""Python reads for immutable native CSR snapshots. No per-edge dictionaries."""

from collections.abc import Mapping
from functools import cached_property
from itertools import chain
from types import MappingProxyType

import numpy as np

from easygraph.gpu._csr_metrics import _Row

from ._native_graphs import DiGraphC
from ._native_graphs import GraphC
from .graph import Graph
from .graph import _missing_neighbors


class _BulkRow(_Row):
    def __getitem__(self, node):
        return MappingProxyType(super().__getitem__(node))

    def items(self):
        return ((v, MappingProxyType(data)) for v, data in super().items())


class _Adjacency(Mapping):
    def __init__(self, row, col, costs, key, ordered):
        from easygraph.gpu._compact import _RangeIndex

        self.index = _RangeIndex(len(row) - 1)
        self.row, self.col, self.costs = row, col, costs
        self.key, self.ordered = key, ordered

    def __len__(self):
        return len(self.index)

    def __iter__(self):
        return iter(self.index)

    def __getitem__(self, node):
        u = self.index[node]
        span = slice(self.row[u], self.row[u + 1])
        values = None if self.costs is None else self.costs[span]
        return _BulkRow(self.col[span], values, self.key, self.ordered)

    def _transpose(self, costs):
        from scipy.sparse import csr_matrix

        data = costs
        if data is None:
            data = np.broadcast_to(np.uint8(1), self.col.shape)
        matrix = csr_matrix((data, self.col, self.row), shape=(len(self), len(self)))
        incoming = matrix.T.tocsr()
        costs = None if costs is None else incoming.data
        for array in (incoming.indptr, incoming.indices, incoming.data):
            array.setflags(write=False)
        return _Adjacency(incoming.indptr, incoming.indices, costs, self.key, True)

    @cached_property
    def transpose(self):
        incoming = self._transpose(self.costs)
        self.__dict__.pop("_unweighted", None)
        return incoming

    @cached_property
    def _unweighted(self):
        return self._transpose(None)

    def incoming(self, weighted):
        # All requests on this immutable snapshot can reuse the same index.
        if weighted or self.costs is None or "transpose" in vars(self):
            return self.transpose
        return self._unweighted


class ReadOnlyCSR:
    """Share one native snapshot between the manifest and native handles."""

    # Ordinary CPU methods that expect native node dictionaries must use rows.
    cflag = 0
    _eggpu_bulk_csr = True
    _mutation_generation = 0
    ego_subgraph = Graph.ego_subgraph
    get_edge_data = Graph.get_edge_data
    nbunch_iter = Graph.nbunch_iter
    run = Graph.run

    def _bind(self, row, col, costs, key, directed, ordered, loops):
        self._adj = _Adjacency(row, col, costs, key, ordered)
        self._directed = directed
        self._mirrored = None
        if not directed:
            from easygraph.gpu._compact import _symmetric

            # A transpose orders every row without touching the original.
            adj = self._adj if ordered else self._adj.transpose
            self._mirrored = _symmetric(adj.row, adj.col, adj.costs)
            if not ordered:
                del self._adj.transpose
        self.num_edges = len(col) if directed else (len(col) + loops) // 2
        self.num_nodes, self.num_entries = len(row) - 1, len(col)
        self.weight_key = key
        self.cache = {}
        self._degree_cache = {}
        self._eggpu_bulk_signature = (id(self), 0)

    @cached_property
    def _workflow_input(self):
        """Let compatible workloads adopt the private arrays without copying."""
        if not self._adj.ordered or self.weight_key not in (None, "weight"):
            return None
        if self.cpp() is not self:
            return self.cpp()._workflow_input
        from easygraph.gpu._compact import CSRGraph

        adj = self._adj
        if adj.costs is not None and adj.costs.min(initial=0) < 0:
            return None
        return CSRGraph._from_owned(
            adj.row,
            adj.col,
            adj.costs,
            directed=self._directed,
            mirrored=self._mirrored,
        )

    def cpp(self):
        return self

    def is_directed(self):
        return self._directed

    def is_multigraph(self):
        return False

    def __len__(self):
        return self.num_nodes

    number_of_nodes = __len__

    @property
    def nodes(self):
        return range(self.num_nodes)

    index2node = nodes

    @property
    def node_index(self):
        return self._adj.index

    def __iter__(self):
        return iter(self.nodes)

    def __contains__(self, node):
        return node in self._adj.index

    has_node = __contains__

    def __getitem__(self, node):
        return self._adj[node]

    @property
    def adj(self):
        return self._adj

    @property
    def pred(self):
        if not self._directed:
            raise AttributeError("An undirected graph has no predecessor view")
        return self._adj.transpose

    _pred = pred

    def neighbors(self, node):
        if node not in self:
            return _missing_neighbors(node)
        return iter(self._adj[node])

    successors = neighbors

    def predecessors(self, node):
        if node not in self:
            return _missing_neighbors(node)
        return iter(self.pred[node])

    def all_neighbors(self, node):
        if not self._directed or node not in self:
            return self.neighbors(node)
        return chain(self.neighbors(node), self.predecessors(node))

    def has_edge(self, u, v):
        return u in self and v in self and v in self._adj[u]

    def number_of_edges(self, u=None, v=None):
        if u is None and v is None:
            return self.num_edges
        return int(self.has_edge(u, v))

    @property
    def edges(self):
        return [
            (u, v, data)
            for u, row in self._adj.items()
            for v, data in row.items()
            if self._directed or u <= v
        ]

    def _degrees(self, weighted, incoming=True, outgoing=True):
        from cpp_easygraph import _bulk_degrees

        return _bulk_degrees(self.cpp(), weighted, incoming, outgoing)

    def degree_values(self, weight=None):
        """Return dense total degrees from the snapshot, counting loops twice."""
        if weight is not None and weight != self.weight_key:
            raise KeyError(f"Bulk graph has no {weight!r} edge attribute")
        if weight not in self._degree_cache:
            self._degree_cache[weight] = self._degrees(weight is not None)
        return self._degree_cache[weight]

    def _degree_map(self, weight, incoming=True, outgoing=True):
        key = weight if weight == self.weight_key else None
        if not self._directed or (incoming and outgoing):
            values = self.degree_values(key)
        else:
            values = self._degrees(key is not None, incoming, outgoing)
        view = memoryview(values)
        return dict(enumerate(map(int, view) if key is None else view))

    def degree(self, weight="weight"):
        return self._degree_map(weight)

    def in_degree(self, weight="weight"):
        return self._degree_map(weight, outgoing=False)

    def out_degree(self, weight="weight"):
        return self._degree_map(weight, incoming=False)

    def size(self, weight=None):
        if weight is None or weight != self.weight_key:
            return self.num_edges
        return float(self.degree_values(weight).sum()) / 2

    @cached_property
    def _incident(self):
        mask = np.diff(self._adj.row) != 0
        if self._directed:
            mask[self._adj.col] = True
        mask.setflags(write=False)
        return mask

    def nonisolated_mask(self):
        return self._incident

    def copy(self):
        return self

    def _selection(self, labels):
        from .directed_graph import DiGraph

        graph = DiGraph() if self._directed else Graph()
        identity = labels is self.node_index
        graph.add_nodes_from(self.nodes if identity else tuple(labels.values()))
        rows = graph.adj
        pred = graph.pred if self._directed else None
        # Build the private rows in CSR order. Replaying undirected edge pairs
        # would move every smaller neighbor to the front of the opposite row.
        # The transposed CSR orders predecessors by original source ID.
        order = sorted(labels) if self._directed and not identity else labels
        for u in order:
            node = u if identity else labels[u]
            row, source = rows[node], self._adj[u]
            if source.ordered and len(source) > 12 * len(labels):
                # Probe a selected hub without constructing all its attributes.
                positions = sorted(i for i in map(source._position, labels) if i >= 0)
            else:
                positions = range(len(source))
            for i in positions:
                v = source.ids[i]
                if not identity and v not in labels:
                    continue
                neighbor = v if identity else labels[v]
                if pred is None and node in rows[neighbor]:
                    row[neighbor] = rows[neighbor][node]
                    continue
                data = {} if source.weights is None else {source.key: source.weights[i]}
                attrs = row[neighbor] = graph._new_edge_attr_dict(data)
                if pred is not None:
                    pred[neighbor][node] = attrs
                elif u == v:
                    graph._raw_selfloop_dict[node] = attrs
                    graph.extra_selfloop = True
        return graph

    def nodes_subgraph(self, from_nodes, *, strict=False):
        from easygraph.functions._node_checks import selected_nodes

        index = self.node_index
        labels = selected_nodes(index, from_nodes, strict)
        # A tensor label can identify an integer row but hash differently.
        # Keep the first requested label for each CSR position.
        if any(type(label) is not int for label in labels):
            positions = {}
            for label in labels:
                positions.setdefault(index[label], label)
            labels = positions
        return self._selection(labels)

    def to_index_node_graph(self, begin_index=0):
        labels = {u: u + begin_index for u in self}
        return self._selection(labels), labels, {i: u for u, i in labels.items()}

    def py(self):
        return self._selection(self.node_index)

    def _immutable(self, *args, **kwargs):
        raise TypeError("Bulk CSR is immutable. Use graph.py() for a mutable graph.")

    add_node = add_nodes = add_nodes_from = remove_node = remove_nodes = _immutable
    add_edge = add_edges = add_edges_from = add_edges_from_file = _immutable
    add_weighted_edge = add_weighted_edges_from = remove_nodes_from = _immutable
    remove_edge = remove_edges = remove_edges_from = _immutable


class BulkGraph(ReadOnlyCSR, GraphC):
    pass


class BulkDiGraph(ReadOnlyCSR, DiGraphC):
    pass
