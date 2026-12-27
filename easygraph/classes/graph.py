import copy
import sys
import warnings
import weakref

from collections.abc import Mapping as _Mapping
from copy import deepcopy
from types import GeneratorType
from typing import Dict
from typing import List
from typing import Tuple

import easygraph as eg
import easygraph.convert as convert

from easygraph._optional import require_torch
from easygraph._state_tracking import EdgeChanges as _EdgeChanges
from easygraph._state_tracking import group_limit as _group_limit
from easygraph._state_tracking import observed as _has_edge_observer
from easygraph.classes._edge_attr_factory import _FactoryTrackedMixin
from easygraph.classes._edge_attr_factory import bind_factory_mapping
from easygraph.classes._state_tracking import notify as _notify_state_mutation
from easygraph.utils.exception import EasyGraphError
from easygraph.utils.exception import EdgeNotFound
from easygraph.utils.sparse import _sorted_coo
from easygraph.utils.sparse import sparse_dropout


# Existing tracked edges notify observers of exactly the keys that changed.
# A subsequent topology notification would discard that information.
_EDITED_ATTRIBUTES = object()


def _plain_attr_keys(keys):
    """These built-in keys cannot change equality between weight lookups."""
    for key in keys:
        if (
            type(key) is not str
            and type(key) is not int
            and type(key) is not bool
            and key is not None
        ):
            return False
    return True


def _degree_weight(data, key, cache=None):
    """Widen narrow scalar weights before accumulating them."""
    if key is None:
        return 1
    weight = data.get(key, 1)
    if type(weight) is int or type(weight) is float:
        return weight
    return _view_weight(weight, cache, key, degree=True)


def _narrow_integer_tensor(value):
    return (
        value.element_size() < 8
        and not value.is_floating_point()
        and not value.is_complex()
    )


def _view_weight(value, cache, key="weight", *, degree=False):
    """Snapshot mutable scalars. In-place edits bypass dictionary callbacks."""
    if type(value) is int or type(value) is float:
        return value
    numpy = sys.modules.get("numpy")
    if numpy is not None and isinstance(value, numpy.generic):
        return value.item() if degree else value
    if numpy is not None and isinstance(value, numpy.ndarray) and value.ndim == 0:
        value = value.item() if degree else value[()]
    else:
        torch = sys.modules.get("torch")
        if torch is None or not isinstance(value, getattr(torch, "Tensor", ())):
            return value
        if degree and value.ndim == 0 and _narrow_integer_tensor(value):
            value = value.long()
        else:
            value = value.clone()
    if cache is not None:
        cache["_mutable_weight", key] = True
    return value


def _prepare_feature_copy(value, memo, seen):
    """Seed deepcopy for non-leaf tensors and flag live numeric attributes."""
    if type(value) in (int, float, str, bool) or id(value) in memo or id(value) in seen:
        return False
    if isinstance(value, getattr(sys.modules.get("torch"), "Tensor", ())):
        if not value.is_leaf:
            memo[id(value)] = value.clone()
        return True
    if isinstance(value, getattr(sys.modules.get("numpy"), "ndarray", ())):
        return value.ndim == 0
    if isinstance(value, (_Mapping, list, tuple, set, frozenset)):
        seen.add(id(value))
        mutable = False
        for item in value.values() if isinstance(value, _Mapping) else value:
            mutable |= _prepare_feature_copy(item, memo, seen)
        return mutable
    return False


def _edge_matrix(edges, weight_key):
    numpy = sys.modules.get("numpy")
    return (
        numpy is not None
        and type(edges) is getattr(numpy, "ndarray", None)
        and edges.ndim == 2
        and edges.shape[1] == (3 if weight_key else 2)
        and edges.dtype.kind in "iuf"
        and edges.dtype.itemsize in (1, 2, 4, 8)
        and len(edges) >= 1024
    )


class _CacheAwareEdgeAttrDict(dict):
    """Edge attributes that invalidate graph-derived state on mutation.

    EasyGraph exposes edge attribute dictionaries through ``G[u][v]``.  A
    plain dict lets callers change a weight without going through a graph
    mutation method, so cached degree/CSR/GPU state can otherwise outlive the
    value from which it was built.
    """

    # Each edge needs one weak owner. A per-edge instance dictionary
    # otherwise costs more than the attributes on most unweighted graphs.
    __slots__ = ("_owner_ref", "__weakref__")

    def __init__(self, owner, *args, **kwargs):
        self._owner_ref = weakref.ref(owner) if owner is not None else None
        dict.__init__(self, *args, **kwargs)

    def _invalidate(self, keys=None):
        owner = self._owner_ref() if self._owner_ref is not None else None
        if owner is not None:
            owner._clear_cache()
            _notify_state_mutation(owner, self, keys)

    def __setitem__(self, key, value):
        dict.__setitem__(self, key, value)
        self._invalidate((key,))

    def __delitem__(self, key):
        dict.__delitem__(self, key)
        self._invalidate((key,))

    def clear(self):
        if self:
            keys = tuple(self)
            dict.clear(self)
            self._invalidate(keys)

    def pop(self, key, *args):
        existed = key in self
        value = dict.pop(self, key, *args)
        if existed:
            self._invalidate((key,))
        return value

    def popitem(self):
        value = dict.popitem(self)
        self._invalidate((value[0],))
        return value

    def setdefault(self, key, default=None):
        if key in self:
            return dict.__getitem__(self, key)
        value = dict.setdefault(self, key, default)
        self._invalidate((key,))
        return value

    def update(self, *args, **kwargs):
        if args or kwargs:
            changes = dict(*args, **kwargs)
            try:
                dict.update(self, changes)
            except BaseException:
                # A later key comparison can fail after earlier writes committed.
                self._invalidate()
                raise
            self._invalidate(changes)

    def __ior__(self, other):
        self.update(other)
        return self

    def __deepcopy__(self, memo, *, skip_weight=False):
        result = type(self)(None)
        memo[id(self)] = result
        for key, value in self.items():
            if skip_weight and key == "weight":
                continue
            dict.__setitem__(
                result, copy.deepcopy(key, memo), copy.deepcopy(value, memo)
            )
        return result

    def __reduce_ex__(self, protocol):
        # Restore contents before Graph.__setstate__ binds the new owner.
        # The weak owner is process-local and is never serialized.
        return (type(self), (None,), None, None, iter(self.items()))


class _ForestRows:
    """Unpack a forest only if a graph dictionary is actually requested."""

    def __init__(self, field):
        self.field = field

    def __get__(self, graph, owner=None):
        if graph is None:
            raise AttributeError(self.field)
        state = vars(graph)
        pending = state.get("_pending_forest")
        if pending is None:
            # Another reader may have installed both mappings since lookup began.
            if self.field in state:
                return state[self.field]
            raise AttributeError(self.field)
        unpack, rows, make_nodes = pending
        if make_nodes is not None and self.field == "_node":
            # Keep the packed edge order available to Graph.edges.
            return state.setdefault("_node", make_nodes(rows[0]))
        if make_nodes is not None and "_node" in state:
            _, adj = unpack(*rows, False, with_nodes=False)
        else:
            # Adjacency-first reads and older extensions build both tables.
            nodes, adj = unpack(*rows, False)
            state.setdefault("_node", nodes)
        state.setdefault("_adj", adj)
        state.pop("_pending_forest", None)
        return state[self.field]


class _AdjacencyRows(_ForestRows):
    """Native trees can supply an empty _adj alongside their edge arrays."""

    def __get__(self, graph, owner=None):
        if graph is None:
            raise AttributeError(self.field)
        state = graph.__dict__
        cache = state.get("cache")
        if cache and ("_lazy_edge_arrays" in cache or "_lazy_edges" in cache):
            graph._materialize_lazy_edges()
        if "_adj" in state:
            return state["_adj"]
        return super().__get__(graph, owner)

    def __set__(self, graph, rows):
        graph.__dict__["_adj"] = rows

    def __delete__(self, graph):
        del graph.__dict__["_adj"]


def _missing_neighbors(node):
    from easygraph.functions._node_checks import warn_missing

    warn_missing(node)
    return iter(())


def _link_edge(row, v, opposite, u, attrs, new):
    """Roll back a new edge if either adjacency mapping rejects it."""
    try:
        row[v] = attrs
        opposite[u] = attrs
    except BaseException:
        if new:
            if row.get(v) is attrs:
                del row[v]
            if opposite.get(u) is attrs:
                del opposite[u]
        raise


class Graph:
    """
    Base class for undirected graphs.

        Nodes are allowed for any hashable Python objects, including int, string, dict, etc.
        Edges are stored as Python dict type, with optional key/value attributes.

    Parameters
    ----------
    graph_attr : keywords arguments, optional (default : None)
        Attributes to add to graph as key=value pairs.

    See Also
    --------
    DiGraph

    Examples
    --------
    Create an empty undirected graph with no nodes and edges.

    >>> G = eg.Graph()

    Create a deep copy graph *G2* from existing Graph *G1*.

    >>> G2 = G1.copy()

    Create an graph with attributes.

    >>> G = eg.Graph(name='Karate Club', date='2020.08.21')

    **Attributes:**

    Returns the adjacency matrix of the graph.

    >>> G.adj

    Returns all the nodes with their attributes.

    >>> G.nodes

    Returns all the edges with their attributes.

    >>> G.edges

    """

    gnn_data_dict_factory = dict
    raw_selfloop_dict = dict
    graph_attr_dict_factory = dict
    node_dict_factory = dict
    node_attr_dict_factory = dict
    adjlist_outer_dict_factory = dict
    adjlist_inner_dict_factory = dict
    edge_attr_dict_factory = dict
    node_index_dict = dict
    _node = _ForestRows("_node")
    _adj = _AdjacencyRows("_adj")

    def __init__(self, incoming_graph_data=None, extra_selfloop=False, **graph_attr):
        self.graph = self.graph_attr_dict_factory()
        self._node = self.node_dict_factory()
        self._adj = self.adjlist_outer_dict_factory()
        self._raw_selfloop_dict = self.raw_selfloop_dict()
        self.extra_selfloop = extra_selfloop
        self._ndata = self.gnn_data_dict_factory()
        self.cache = {}
        # Monotonic correctness token for graph-derived host/device state.
        # All supported public topology and edge-attribute mutations reach
        # _clear_cache(), including mutations through G[u][v].
        self._mutation_generation = 0
        self._node_index = self.node_index_dict()
        self.cflag = 0
        self._id = 0
        self.device = "cpu"
        if incoming_graph_data is not None:
            convert.to_easygraph_graph(incoming_graph_data, create_using=self)
        self.graph.update(graph_attr)

    def __iter__(self):
        return iter(self._node)

    def __len__(self):
        return len(self._node)

    def __contains__(self, node):
        try:
            return node in self._node
        except TypeError:
            return False

    def __getitem__(self, node):
        return self._adj[node]

    def __getstate__(self):
        if "_pending_forest" in self.__dict__:
            _ = self._node, self._adj
        state = self.__dict__.copy()
        # A concurrent reader may still be retiring the now-expanded forest.
        state.pop("_pending_forest", None)
        # Lazy edge arrays are authoritative graph data; preserve them while
        # dropping process-local EGGPU handles and prepared representations.
        state["cache"] = {
            key: value
            for key, value in self.cache.items()
            if not (isinstance(key, str) and key.startswith("__eggpu"))
        }
        if getattr(self._node, "_implicit_range", False):
            # Pickling dict.items() would expand the whole range and replay
            # writes before the compact mapping knows its size.
            state["_implicit_nodes"] = (
                type(self._node),
                len(self._node),
                vars(self._node),
                type(self._node_index),
            )
            del state["_node"], state["_node_index"]
            state["cache"].pop("node_index", None)
            state["cache"].pop("index2node", None)
        return state

    def __copy__(self):
        # Sharing owner-bound edge dictionaries would direct invalidation to
        # the original graph. Use the public structural-copy contract.
        self._materialize_lazy_edges()
        return self.copy()

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "_mutation_generation" not in state:
            # Pre-1.7 pickles can cache views of plain edge dictionaries.
            # Rebuild those views after binding the restored edges below.
            self._mutation_generation = 0
            self.__dict__.setdefault("device", "cpu")
            projection = self.cache.get("e_both_side")
            self.cache = {
                key: value
                for key, value in self.cache.items()
                if key in ("_lazy_edges", "_lazy_edge_arrays", "_lazy_edge_count")
            }
            # HyperGCN stored its propagation edges (including unit loops)
            # as tuples. Ordinary cached adjacency pairs were lists.
            if projection and projection[0] and isinstance(projection[0][0], tuple):
                self.cache["e_both_side"] = projection
        implicit = self.__dict__.pop("_implicit_nodes", None)
        if implicit is not None:
            nodes, size, attributes, index = implicit
            self._node = nodes(size)
            vars(self._node).update(attributes)
            self._node_index = index(size)
            self.cache["node_index"] = self.cache["index2node"] = self._node_index
        if (
            self.cache.get("_lazy_edge_arrays") is not None
            or self.cache.get("_lazy_edges") is not None
        ):
            # The first read will create the owner-bound mappings.
            return
        rebound = {}
        owner = weakref.ref(self)
        multigraph = self.is_multigraph()
        for adjacency in (self._adj, getattr(self, "_pred", {})):
            for neighbours in adjacency.values():
                for endpoint, data in list(neighbours.items()):
                    entries = data if multigraph else {endpoint: data}
                    for key, attrs in list(entries.items()):
                        identity = id(attrs)
                        if identity not in rebound:
                            if isinstance(attrs, _CacheAwareEdgeAttrDict):
                                attrs._owner_ref = owner
                                rebound[identity] = attrs
                            elif isinstance(attrs, _FactoryTrackedMixin):
                                attrs._bind_owner(self)
                                rebound[identity] = attrs
                            else:
                                rebound[identity] = self._new_edge_attr_dict(attrs)
                        if multigraph:
                            data[key] = rebound[identity]
                        else:
                            neighbours[endpoint] = rebound[identity]

    def _new_edge_attr_dict(self, data=None):
        """Create an owner-bound edge attribute mapping."""
        if type(data) is dict and self.edge_attr_dict_factory is dict:
            result = dict.__new__(_CacheAwareEdgeAttrDict)
            result._owner_ref = weakref.ref(self)
            if data:
                dict.update(result, data)
            return result
        if isinstance(data, _FactoryTrackedMixin) and data._has_owner(self):
            return data
        if isinstance(data, _CacheAwareEdgeAttrDict):
            owner = data._owner_ref() if data._owner_ref is not None else None
            if owner is self:
                return data
            if self.edge_attr_dict_factory is not dict:
                data = dict(data)
        if data is None:
            data = {}
        factory = self.edge_attr_dict_factory
        if factory is dict:
            return _CacheAwareEdgeAttrDict(self, data)
        return bind_factory_mapping(factory(), self, data)

    def _copy_edge_attr_factory_to(self, graph):
        """Preserve an explicitly configured instance factory on copies."""
        if "edge_attr_dict_factory" in self.__dict__:
            factory = self.__dict__["edge_attr_dict_factory"]
            if getattr(factory, "__self__", None) is self:
                factory = factory.__func__.__get__(graph, type(graph))
            graph.edge_attr_dict_factory = factory

    def _materialize_lazy_edges(self):
        lazy_edges = self.cache.get("_lazy_edges")
        if lazy_edges is None:
            return self._materialize_lazy_edge_arrays()
        return self._install_lazy_edges(lazy_edges)

    def _install_lazy_edges(self, records):
        """Keep the original payload intact until both rows and edges are ready."""
        adj = self.adjlist_outer_dict_factory()
        for node in self._node:
            adj[node] = self.adjlist_inner_dict_factory()
        added = {}
        edges = []
        factory = self.edge_attr_dict_factory
        for u, v, data in records:
            for node in (u, v):
                if node not in adj:
                    added[node] = self.node_attr_dict_factory()
                    adj[node] = self.adjlist_inner_dict_factory()
            if factory is dict:
                attrs = self._new_edge_attr_dict(data)
            else:
                # A factory update can notify its owners and evict the payload.
                # Bind the new graph only after all its rows have succeeded.
                attrs = bind_factory_mapping(factory(), None)
                if data:
                    attrs.update(data)
            adj[u][v] = adj[v][u] = attrs
            edges.append((u, v, attrs))
        if factory is not dict:
            for _, _, attrs in edges:
                attrs._bind_owner(self)
        if added:
            for node, data in added.items():
                self._node[node] = data
                self._node_index[node] = self._id
                self._id += 1
            self.cache.pop("index2node", None)
            self.cache.pop("node_index", None)
        self._adj = adj
        self.cache["edges"] = self.cache["edge"] = edges
        self.cache.pop("_lazy_edge_arrays", None)
        self.cache.pop("_lazy_edges", None)
        self.cache.pop("_lazy_edge_count", None)
        return edges

    def _prepare_topology_write(self):
        """Preserve lazy MST rows when a graph becomes mutable."""
        if self.cache:
            self._materialize_lazy_edges()
        if getattr(self._node, "_implicit_range", False):
            # A compact native tree supports sparse attribute updates, but
            # adding or removing a vertex changes the implicit node domain.
            self._node = dict(self._node.items())
            self._node_index = {u: i for i, u in enumerate(self._node)}
            self._id = len(self._node)

    def _materialize_lazy_edge_arrays(self):
        lazy_arrays = self.cache.get("_lazy_edge_arrays")
        if lazy_arrays is None:
            return None
        src_idx, dst_idx, weights, weight_key = lazy_arrays
        if not len(src_idx) == len(dst_idx) == len(weights):
            raise ValueError("Inconsistent forest array lengths")
        labels = self.index2node

        def records():
            for src, dst, weight in zip(src_idx, dst_idx, weights):
                try:
                    u, v = labels[int(src)], labels[int(dst)]
                except (KeyError, IndexError):
                    raise ValueError("Invalid forest endpoint") from None
                yield u, v, {weight_key: float(weight)}

        return self._install_lazy_edges(records())

    @property
    def ndata(self):
        return self._ndata

    @property
    def adj(self):
        """
        Return the adjacency matrix
        """
        return self._adj

    @property
    def nodes(self):
        """
        return [node for node in self._node]
        """
        return self._node

    def _native_edges(self):
        pending = self.__dict__.get("_pending_forest")
        if pending is not None:
            unpack, rows, _ = pending
            return unpack(*rows, True)
        if len(self._node) >= 2048 and type(self._adj) is dict:
            from ._native_graphs import _cpp

            scan = getattr(_cpp, "_graph_edges", None)
            if scan is not None:
                return scan(self._adj, self.is_directed())
        return None

    def _native_degree(self, weight, *, incoming=True, outgoing=True):
        if (
            len(self._node) >= 2048
            and type(weight) is str
            and type(self._adj) is dict
            and type(self._node) is dict
            and self.edge_attr_dict_factory is dict
        ):
            from ._native_graphs import _cpp

            scan = getattr(_cpp, "_graph_weighted_degree", None)
            if scan is not None:
                return scan(
                    self._node,
                    self._adj,
                    weight,
                    _CacheAwareEdgeAttrDict,
                    self.is_directed(),
                    incoming,
                    outgoing,
                )
        return None

    @property
    def edges(self):
        """
        Return an edge list
        """
        if "_lazy_edges" in self.cache or "_lazy_edge_arrays" in self.cache:
            self._materialize_lazy_edges()
        if self.cache.get("edges") is not None:
            return self.cache["edges"].copy()
        if "edge" not in self.cache:
            entries = self._native_edges() if type(self) is Graph else None
            self.cache["edge"] = (
                list(self._iter_adjacency_edges()) if entries is None else entries
            )
        # Keep the public list independent while retaining the authoritative
        # attribute mappings. Sorting a result must not reorder the graph.
        return self.cache["edge"].copy()

    def _iter_adjacency_edges(self):
        # Both orientations share one attribute mapping. A set of completed
        # rows avoids retaining two endpoint tuples per edge and still emits
        # each self-loop once in the original adjacency order.
        visited = set()
        for u, neighbors in self._adj.items():
            for v, attrs in neighbors.items():
                if v not in visited:
                    yield u, v, attrs
            visited.add(u)

    @property
    def name(self):
        """String identifier of the graph.

        This graph attribute appears in the attribute dict G.graph
        keyed by the string `"name"`. as well as an attribute (technically
        a property) `G.name`. This is entirely user controlled.
        """
        return self.graph.get("name", "")

    @property
    def e_both_side(self, weight="weight") -> Tuple[List[List], List[float]]:
        r"""Return the list of edges including both directions."""
        if self.cache.get("e_both_side") is not None:
            return self.cache["e_both_side"]
        edges, weights = [], []
        self._materialize_lazy_edges()
        visited = set()
        directed = self.is_directed()
        parallel = self.is_multigraph()
        for u, row in self._adj.items():
            for v, entry in row.items():
                if not directed and v in visited:
                    continue
                for data in entry.values() if parallel else (entry,):
                    if weight not in data:
                        warnings.warn("There is no property %s,default to 1" % weight)
                    value = _view_weight(data.get(weight, 1.0), self.cache, weight)
                    edges.append([u, v])
                    weights.append(value)
                    if not directed:
                        edges.append([v, u])
                        weights.append(value)
            if not directed:
                visited.add(u)
        return self._cache_weighted("e_both_side", (edges, weights), weight)

    def _cache_weighted(self, key, value, weight="weight"):
        if ("_mutable_weight", weight) not in self.cache:
            self.cache[key] = value
        return value

    def _native_adjacency(self, torch, positions):
        if (
            len(self._node) < 2048
            or type(self._adj) is not dict
            or type(positions) is not dict
            or torch.get_default_dtype() not in (torch.float32, torch.float64)
        ):
            return None
        from .directed_graph import DiGraph

        if (
            type(self) not in (Graph, DiGraph)
            or self.edge_attr_dict_factory is not dict
        ):
            return None
        from ._native_graphs import _cpp

        convert_rows = getattr(_cpp, "_graph_tensor_coo", None)
        if convert_rows is None:
            return None
        packed = convert_rows(
            self._adj, positions, self.is_directed(), _CacheAwareEdgeAttrDict
        )
        if packed is None:
            return None
        indices, values, integral = packed
        dtype = torch.long if integral else torch.get_default_dtype()
        n = len(positions)
        # frombuffer preserves ownership without requiring PyTorch's
        # NumPy ABI to match the version used by the optional C++ module.
        if values.size and hasattr(torch, "frombuffer"):
            points = torch.frombuffer(indices, dtype=torch.long).view(2, -1)
            data = torch.frombuffer(values, dtype=torch.float64)
            return _sorted_coo(
                torch,
                points.to(device=self.device),
                data.to(dtype=dtype).to(device=self.device),
                (n, n),
            )
        return None

    @property
    def A(self):
        r"""Return the adjacency matrix :math:`\mathbf{A}` of the sample graph with ``torch.sparse_coo_tensor`` format. Size :math:`(|\mathcal{V}|, |\mathcal{V}|)`.
        """
        torch = require_torch("Graph tensor operations")

        if self.cache.get("A") is None:
            # GNN tensors use contiguous positions even for string labels,
            # isolated nodes, and nonconsecutive integer node IDs. Preserve
            # precomputed hypergraph projections when one was supplied.
            self._materialize_lazy_edges()
            n = len(self._node)
            positions = self.node_index
            if "e_both_side" not in self.cache:
                packed = self._native_adjacency(torch, positions)
                if packed is not None:
                    self.cache["A"] = packed
                    return packed
            rows, columns, values = [], [], []
            if "e_both_side" in self.cache or self.is_multigraph():
                edges, values = self.e_both_side
                for u, v in edges:
                    rows.append(positions[u])
                    columns.append(positions[v])
            else:
                directed = self.is_directed()
                for u, neighbors in self.adj.items():
                    i = positions[u]
                    for v, attrs in neighbors.items():
                        value = _view_weight(attrs.get("weight", 1.0), self.cache)
                        rows.append(i)
                        columns.append(positions[v])
                        values.append(value)
                        if not directed and u == v:
                            # Two incidences, as in degree and e_both_side.
                            rows.append(i)
                            columns.append(i)
                            values.append(value)
            # Coalescing sums parallel edges and both incidences of loops.
            values = torch.as_tensor(values)
            if _narrow_integer_tensor(values):
                values = values.long()
            adjacency = torch.sparse_coo_tensor(
                indices=torch.tensor((rows, columns), dtype=torch.long),
                values=values,
                size=(n, n),
                device=self.device,
            ).coalesce()
            return self._cache_weighted("A", adjacency)
        return self.cache["A"]

    def _degree_values(self, adjacency=None):
        """Compute row sums without constructing an intermediate sparse vector."""
        if self.cache.get("D_v_value") is None:
            adj = self.A.coalesce() if adjacency is None else adjacency
            values = adj.values()
            degrees = values.new_zeros(len(self._node))
            degrees.index_add_(0, adj.indices()[0], values)
            return self._cache_weighted("D_v_value", degrees)
        return self.cache["D_v_value"]

    def _degree_scale(self, adjacency=None):
        """Use the same factors for the diagonal and the normalized adjacency."""
        torch = require_torch("Graph tensor operations")
        if self.cache.get("_degree_scale") is None:
            degrees = self._degree_values(adjacency)
            factors = degrees**-0.5
            factors.masked_fill_(torch.isinf(factors), 0)
            return self._cache_weighted("_degree_scale", factors)
        return self.cache["_degree_scale"]

    @property
    def D_v_neg_1_2(self):
        """Return the inverse square root of the degree matrix in sparse COO."""
        torch = require_torch("Graph tensor operations")
        if self.cache.get("D_v_neg_1_2") is None:
            factors = self._degree_scale()
            n = factors.numel()
            diagonal = torch.arange(n, device=factors.device)
            diagonal = _sorted_coo(
                torch, torch.stack((diagonal, diagonal)), factors.clone(), (n, n)
            )
            return self._cache_weighted("D_v_neg_1_2", diagonal)
        return self.cache["D_v_neg_1_2"]

    @property
    def index2node(self):
        """
        Assign an integer index for each node (start from 0)
        """
        if self.cache.get("index2node", None) is None:
            self.cache["index2node"] = dict(enumerate(self.nodes))
        return self.cache["index2node"]

    @property
    def node_index(self):
        """
        Assign an integer index for each node (start from 0)
        """
        if self.cache.get("node_index", None) is None:
            self.cache["node_index"] = {u: i for i, u in enumerate(self.nodes)}
        return self.cache["node_index"]

    @property
    def e(self) -> Tuple[List[List[int]], List[float]]:
        r"""Return the edge list, weight list and property list in the graph."""

        if self.cache.get("e", None) is None:
            self._materialize_lazy_edges()
            node_index = self.node_index
            e_list, w_list, e_property_list = [], [], []
            v_property_list = list(self.nodes.values())
            mutable_properties = False
            # Preserve both the public edge order and the historical ownership
            # of non-weight attributes. Skip copying a discarded weight.
            for edge in self.edges:
                # Parallel edges also carry a key before the attribute mapping.
                u, v, attrs = edge[0], edge[1], edge[-1]
                e_list.append((node_index[u], node_index[v]))
                weight = attrs.get("weight", 1.0)
                w_list.append(_view_weight(weight, self.cache))
                if "weight" not in attrs:
                    e_property_list.append(attrs)
                elif type(attrs) is _CacheAwareEdgeAttrDict and len(attrs) == 1:
                    e_property_list.append({})
                else:
                    memo = {}
                    if type(attrs) is _CacheAwareEdgeAttrDict or (
                        isinstance(attrs, _FactoryTrackedMixin)
                        and isinstance(attrs, dict)
                    ):
                        # Another property can hold the very same array as
                        # the weight. Only the weight key is excluded.
                        seen = {id(attrs)}
                        for key, value in attrs.items():
                            if key != "weight":
                                mutable_properties |= _prepare_feature_copy(
                                    value, memo, seen
                                )
                        extra = attrs.__deepcopy__(memo, skip_weight=True)
                    else:
                        mutable_properties |= _prepare_feature_copy(attrs, memo, set())
                        extra = deepcopy(attrs, memo)
                        del extra["weight"]
                    e_property_list.append(extra)
            result = (e_list, w_list, v_property_list, e_property_list)
            return result if mutable_properties else self._cache_weighted("e", result)
        return self.cache["e"]

    @property
    def D_v(self):
        """Return the degree diagonal as a sparse CSR tensor."""
        torch = require_torch("Graph tensor operations")
        if self.cache.get("D_v") is None:
            degrees = self._degree_values()
            n = degrees.numel()
            diagonal = torch.sparse_csr_tensor(
                torch.arange(n + 1, device=degrees.device),
                torch.arange(n, device=degrees.device),
                degrees.clone(),
                (n, n),
            )
            return self._cache_weighted("D_v", diagonal)
        return self.cache["D_v"]

    def add_extra_selfloop(self):
        r"""Add extra selfloops to the graph."""
        self._materialize_lazy_edges()
        self._has_extra_selfloop = True
        self._clear_cache()

    def remove_extra_selfloop(self):
        r"""Remove extra selfloops from the graph."""
        self._materialize_lazy_edges()
        self._has_extra_selfloop = False
        self._clear_cache()

    def remove_selfloop(self):
        """Remove stored loops, including parallel ones, without dropping nodes."""
        self._materialize_lazy_edges()
        pred = self._pred if self.is_directed() else None
        try:
            for u, row in self._adj.items():
                if u in row:
                    del row[u]
                    if pred is not None:
                        del pred[u][u]
            if hasattr(self, "_raw_selfloop_dict"):
                self._raw_selfloop_dict.clear()
                self.extra_selfloop = False
            self._has_extra_selfloop = False
        finally:
            self._clear_cache()

    def nbr_v(self, v_idx: int) -> Tuple[List[int], List[float]]:
        r"""Return a vertex list of the neighbors of the vertex ``v_idx``.

        Args:
            ``v_idx`` (``int``): The index of the vertex.
        """
        return self.N_v(v_idx).cpu().numpy().tolist()

    def N_v(self, v_idx: int) -> Tuple[List[int], List[float]]:
        r"""Return the neighbors of the vertex ``v_idx`` with ``torch.Tensor`` format.

        Args:
            ``v_idx`` (``int``): The index of the vertex.
        """
        require_torch("Graph tensor operations")
        sub_v_set = self.A[v_idx]._indices()[0].clone()
        return sub_v_set

    def clone(self):
        r"""Clone the graph."""
        return self.copy()

    @name.setter
    def name(self, s):
        """
        Set graph name

        Parameters
        ----------
        s : name
        """
        self.graph["name"] = s

    def degree(self, weight="weight"):
        """Returns the weighted degree of of each node.

        Parameters
        ----------
        weight : string, optional (default: 'weight')
            Weight key of the original weighted graph.

        Returns
        -------
        degree : dict
            Each node's (key) weighted degree (value).

        Notes
        -----
        If the graph is not weighted, all the weights will be regarded as 1.

        Examples
        --------
        You can call with no attributes, if 'weight' is the weight key:

        >>> G.degree()

        if you have customized weight key 'weight_1'.

        >>> G.degree(weight='weight_1')

        """
        cache_key = ("degree", weight)
        if cache_key in self.cache:
            return self.cache[cache_key]
        if weight is None and type(self) is Graph:
            # A self-loop occurs once in the adjacency and twice in degree.
            degree = {u: len(row) + (u in row) for u, row in self.adj.items()}
            self.cache[cache_key] = degree
            return degree
        degree = dict()
        if (
            type(self) is Graph
            and "edges" not in self.cache
            and "_lazy_edges" not in self.cache
            and "_lazy_edge_arrays" not in self.cache
        ):
            degree = self._native_degree(weight)
            if degree is not None:
                self.cache[cache_key] = degree
                return degree
            degree = {}
            edges = self._iter_adjacency_edges()
        else:
            edges = self.edges
        for u, v, d in edges:
            cost = _degree_weight(d, weight, self.cache)
            degree[u] = degree[u] + cost if u in degree else cost
            degree[v] = degree[v] + cost if v in degree else cost

        # For isolated nodes
        for node in self.nodes:
            if node not in degree:
                degree[node] = 0
        return self._cache_weighted(cache_key, degree, weight)

    def order(self):
        """Returns the number of nodes in the graph.

        Returns
        -------
        nnodes : int
            The number of nodes in the graph.

        See Also
        --------
        number_of_nodes: identical method
        __len__: identical method

        Examples
        --------
        >>> G = eg.path_graph(3)  # or DiGraph, MultiGraph, MultiDiGraph, etc
        >>> G.order()
        3
        """
        return len(self._node)

    def size(self, weight=None):
        """Returns the number of edges or total of all edge weights.

        Parameters
        -----------
        weight : String or None, optional
            The weight key. If None, it will calculate the number of
            edges, instead of total of all edge weights.

        Returns
        -------
        size : int or float, optional (default: None)
            The number of edges or total of all edge weights.

        Examples
        --------

        Returns the number of edges in G:

        >>> G.size()

        Returns the total of all edge weights in G:

        >>> G.size(weight='weight')

        """
        lazy_edge_count = self.cache.get("_lazy_edge_count")
        if lazy_edge_count is not None and weight is None:
            return int(lazy_edge_count)
        key = "size" if weight is None else ("size", weight)
        if key not in self.cache:
            if weight is None and type(self) is Graph:
                pending = self.__dict__.get("_pending_forest")
                if pending is not None:
                    return len(pending[1][2])  # One attribute mapping per edge.
                count = sum(len(row) + (u in row) for u, row in self.adj.items())
                self.cache[key] = count // 2
            else:
                total = sum(self.degree(weight=weight).values())
                if weight is not None and ("degree", weight) not in self.cache:
                    # Live degree views can change without a dictionary write.
                    return total / 2
                self.cache[key] = total // 2 if weight is None else total / 2
        return self.cache[key]

    # GCN Laplacian smoothing
    @property
    def L_GCN(self):
        r"""Return the GCN Laplacian matrix :math:`\mathcal{L}_{GCN}` of the graph with ``torch.sparse_coo_tensor`` format. Size :math:`(|\mathcal{V}|, |\mathcal{V}|)`.

        .. math::
            \mathcal{L}_{GCN} = \mathbf{\hat{D}}_v^{-\frac{1}{2}} \mathbf{\hat{A}} \mathbf{\hat{D}}_v^{-\frac{1}{2}}

        """
        torch = require_torch("Graph tensor operations")

        if self.cache.get("L_GCN") is None:
            # Diagonal multiplication preserves the coalesced sparsity
            # pattern. Scale each value once per endpoint, including loops.
            # Normalization promotes integer edge weights to floating point.
            adj = self.A.coalesce()
            indices = adj.indices()
            factors = self._degree_scale(adj)
            values = factors.index_select(0, indices[0]) * adj.values()
            values = values * factors.index_select(0, indices[1])
            result = _sorted_coo(torch, indices.clone(), values, adj.shape)
            return self._cache_weighted("L_GCN", result)
        return self.cache["L_GCN"]

    def smoothing_with_GCN(self, X, drop_rate=0.0):
        r"""Return the smoothed feature matrix with GCN Laplacian matrix :math:`\mathcal{L}_{GCN}`.

        Args:
            ``X`` (``torch.Tensor``): Vertex feature matrix. Size :math:`(|\mathcal{V}|, C)`.
            ``drop_rate`` (``float``): Dropout rate. Randomly dropout the connections in adjacency matrix with probability ``drop_rate``. Default: ``0.0``.
        """
        torch = require_torch("Graph tensor operations")

        if drop_rate != 0.0:
            L_GCN = sparse_dropout(self.L_GCN, drop_rate)
        else:
            L_GCN = self.L_GCN

        # The feature tensor specifies the execution device. Do not move
        # an existing graph cache in place or detach a differentiable input.
        if not (X.is_floating_point() or X.is_complex()):
            X = X.to(dtype=L_GCN.dtype)
        return torch.sparse.mm(L_GCN.to(device=X.device, dtype=X.dtype), X)

    def number_of_edges(self, u=None, v=None):
        """Returns the number of edges between two nodes.

        Parameters
        ----------
        u, v : nodes, optional (default=all edges)
            If u and v are specified, return the number of edges between
            u and v. Otherwise return the total number of all edges.

        Returns
        -------
        nedges : int
            The number of edges in the graph.  If nodes `u` and `v` are
            specified return the number of edges between those nodes. If
            the graph is directed, this only returns the number of edges
            from `u` to `v`. A missing endpoint gives zero.

        See Also
        --------
        size

        Examples
        --------
        For undirected graphs, this method counts the total number of
        edges in the graph:

        >>> G = eg.path_graph(4)
        >>> G.number_of_edges()
        3

        If you specify two nodes, this counts the total number of edges
        joining the two nodes:

        >>> G.number_of_edges(0, 1)
        1

        For directed graphs, this method can count the total number of
        directed edges from `u` to `v`:

        >>> G = eg.DiGraph()
        >>> G.add_edge(0, 1)
        >>> G.add_edge(1, 0)
        >>> G.number_of_edges(0, 1)
        1

        """
        if u is None and v is None and self.cache.get("_lazy_edge_count") is not None:
            return int(self.cache["_lazy_edge_count"])
        if u is None and v is None:
            return int(self.size())
        return int(self.has_edge(u, v))

    def nbunch_iter(self, nbunch=None):
        """Iterate existing labels in input order, preserving duplicates.

        None selects every node. A missing scalar warns and yields nothing.
        In a collection, entries that are not nodes are silently ignored.
        Wrap a string in a list to select one node, or use list(text) to
        select its individual characters.
        """
        if nbunch is None:
            return iter(self)
        from easygraph.functions._node_checks import node_bunch

        return node_bunch(getattr(self, "_node", self), nbunch)

    def neighbors(self, node):
        """Returns an iterator of a node's neighbors.

        Parameters
        ----------
        node : Hashable
            The target node.

        Returns
        -------
        neighbors : iterator
            An iterator of a node's neighbors.

        Examples
        --------
        >>> G = eg.Graph()
        >>> G.add_edges([(1,2), (2,3), (2,4)])
        >>> for neighbor in G.neighbors(node=2):
        ...     print(neighbor)

        """
        adj = self._adj
        try:
            return iter(adj[node])
        except (KeyError, TypeError):
            return _missing_neighbors(node)

    all_neighbors = neighbors

    def add_node(self, node_for_adding, **node_attr):
        """Add one node

        Add one node, type of which is any hashable Python object, such as int, string, dict, or even Graph itself.
        You can add with node attributes using Python dict type.

        Parameters
        ----------
        node_for_adding : any hashable Python object
            Nodes for adding.

        node_attr : keywords arguments, optional
            The node attributes.
            You can customize them with different key-value pairs.

        See Also
        --------
        add_nodes

        Examples
        --------
        >>> G.add_node('a')
        >>> G.add_node('hello world')
        >>> G.add_node('Jack', age=10)

        >>> G.add_node('Jack', **{
        ...     'age': 10,
        ...     'gender': 'M'
        ... })

        """
        self._prepare_topology_write()
        if "node_attr" in node_attr:
            node_attr = node_attr.get("node_attr")
        try:
            self._add_one_node(node_for_adding, node_attr)
        finally:
            self._clear_cache()

    def add_nodes(self, nodes_for_adding: list, nodes_attr: List[Dict] = []):
        """Add nodes with a list of nodes.

        Parameters
        ----------
        nodes_for_adding : list

        nodes_attr : list of dict
            The corresponding attribute for each of *nodes_for_adding*.

        See Also
        --------
        add_node

        Examples
        --------
        Add nodes with a list of nodes.
        You can add with node attributes using a list of Python dict type,
        each of which is the attribute of each node, respectively.

        >>> G.add_nodes([1, 2, 'a', 'b'])
        >>> G.add_nodes(range(1, 200))

        >>> G.add_nodes(['Jack', 'Tom', 'Lily'], nodes_attr=[
        ...     {
        ...         'age': 10,
        ...         'gender': 'M'
        ...     },
        ...     {
        ...         'age': 11,
        ...         'gender': 'M'
        ...     },
        ...     {
        ...         'age': 10,
        ...         'gender': 'F'
        ...     }
        ... ])

        """
        self._prepare_topology_write()
        self._add_node_batch(nodes_for_adding, nodes_attr)

    def _add_node_batch(self, nodes_for_adding, nodes_attr):
        if nodes_attr is None:
            nodes_attr = []
        if not len(nodes_attr) == 0:  # Nodes attributes included in input
            assert len(nodes_for_adding) == len(
                nodes_attr
            ), "Nodes and Attributes lists must have same length."
        else:
            nodes_attr = None

        observed = _has_edge_observer(self)
        published = False
        try:
            for i in range(len(nodes_for_adding)):
                try:
                    data = {} if nodes_attr is None else nodes_attr[i]
                    self._add_one_node(nodes_for_adding[i], data)
                except Exception as err:
                    print(err)
                if observed:
                    self._clear_cache()
            published = observed
        finally:
            if not published:
                self._clear_cache()

    def add_nodes_from(self, nodes_for_adding, **attr):
        """Add multiple nodes.

        Parameters
        ----------
        nodes_for_adding : iterable container
            A container of nodes (list, dict, set, etc.).
            OR
            A container of (node, attribute dict) tuples.
            Node attributes are updated using the attribute dict.
        attr : keyword arguments, optional (default= no attributes)
            Update attributes for all nodes in nodes.
            Node attributes specified in nodes as a tuple take
            precedence over attributes specified via keyword arguments.

        See Also
        --------
        add_node

        Examples
        --------
        >>> G = eg.Graph()  # or DiGraph, MultiGraph, MultiDiGraph, etc
        >>> G.add_nodes_from("Hello")
        >>> K3 = eg.Graph([(0, 1), (1, 2), (2, 0)])
        >>> G.add_nodes_from(K3)
        >>> sorted(G.nodes(), key=str)
        [0, 1, 2, 'H', 'e', 'l', 'o']

        Use keywords to update specific node attributes for every node.

        >>> G.add_nodes_from([1, 2], size=10)
        >>> G.add_nodes_from([3, 4], weight=0.4)

        Use (node, attrdict) tuples to update attributes for specific nodes.

        >>> G.add_nodes_from([(1, dict(size=11)), (2, {"color": "blue"})])
        >>> G.nodes[1]["size"]
        11
        >>> H = eg.Graph()
        >>> H.add_nodes_from(G.nodes(data=True))
        >>> H.nodes[1]["size"]
        11

        """
        self._prepare_topology_write()
        self._insert_nodes(nodes_for_adding, attr, directed=False)

    def _insert_nodes(self, nodes_for_adding, attr, *, directed):
        # Iterators and observers may query the graph between records.
        stream = _has_edge_observer(self) or type(nodes_for_adding) not in (
            list,
            tuple,
            range,
            dict,
            set,
        )
        nodes, adj = self._node, self._adj
        pred = self._pred if directed else None
        inner = self.adjlist_inner_dict_factory
        attrs = self.node_attr_dict_factory
        plain = (
            not stream
            and not attr
            and inner is dict
            and attrs is dict
            and type(nodes) is type(adj) is dict
            and (not directed or type(pred) is dict)
            and (type(self) is Graph or type(self) is eg.DiGraph)
        )
        published = False
        try:
            for n in nodes_for_adding:
                try:
                    newnode = n not in nodes
                    newdict = attr
                except TypeError:
                    n, ndict = n
                    newnode = n not in nodes
                    newdict = attr.copy()
                    newdict.update(ndict)
                if newnode:
                    if n is None:
                        raise ValueError("None cannot be a node")
                    if plain:
                        adj[n] = {}
                        if directed:
                            pred[n] = {}
                        nodes[n] = newdict.copy() if newdict else {}
                        continue
                    self._add_node_rows(n, adj, pred)
                if newdict or not plain:
                    nodes[n].update(newdict)
                if stream:
                    self._clear_cache()
            published = stream
        finally:
            if not published:
                self._clear_cache()

    def _add_node_rows(self, node, adj, pred=None):
        """Create all rows before publishing the label to either index."""
        row = self.adjlist_inner_dict_factory()
        if pred is not None:
            incoming = self.adjlist_inner_dict_factory()
        attrs = self.node_attr_dict_factory()
        try:
            adj[node] = row
            if pred is not None:
                pred[node] = incoming
            self._node[node] = attrs
        except BaseException:
            adj.pop(node, None)
            if pred is not None:
                pred.pop(node, None)
            self._node.pop(node, None)
            raise
        return attrs

    def _add_one_node(self, one_node_for_adding, node_attr: dict = {}):
        node = one_node_for_adding
        if node is None:
            raise AssertionError("Nodes can not be None.")
        hash(node)
        if node not in self._node:
            attr_dict = self._add_node_rows(node, self._adj)
            self._node_index[node] = self._id
            self._id += 1
            attr_dict.update(node_attr)
        else:  # If already exists, there is no complain and still updating the node attribute
            self._node[node].update(node_attr)

    def add_edge(self, u_of_edge, v_of_edge, **edge_attr):
        """Add one edge.

        Parameters
        ----------
        u_of_edge : object
            One end of this edge

        v_of_edge : object
            The other one end of this edge

        edge_attr : keywords arguments, optional
            The attribute of the edge.

        Notes
        -----
        Nodes of this edge will be automatically added to the graph, if they do not exist.

        See Also
        --------
        add_edges

        Examples
        --------

        >>> G.add_edge(1,2)
        >>> G.add_edge('Jack', 'Tom', weight=10)

        Add edge with attributes, edge weight, for example,

        >>> G.add_edge(1, 2, **{
        ...     'weight': 20
        ... })

        """
        if type(self) is not Graph or self.cache or type(self._node) is not dict:
            self._prepare_topology_write()
        if "edge_attr" in edge_attr:
            edge_attr = edge_attr.get("edge_attr")
        change = None
        try:
            change = self._add_one_edge(u_of_edge, v_of_edge, edge_attr)
        finally:
            if change is not _EDITED_ATTRIBUTES:
                self._clear_cache()

    def add_weighted_edge(self, u_of_edge, v_of_edge, weight):
        """Add a weighted edge

        Parameters
        ----------
        u_of_edge : start node

        v_of_edge : end node

        weight : weight value

        Examples
        --------
        Add a weighted edge

        >>> G.add_weighted_edge( 1 , 3 , 1.0)

        """
        self._prepare_topology_write()
        change = None
        try:
            change = self._add_one_edge(
                u_of_edge, v_of_edge, edge_attr={"weight": weight}
            )
        finally:
            if change is not _EDITED_ATTRIBUTES:
                self._clear_cache()

    def add_edges(self, edges_for_adding, edges_attr: List[Dict] = []):
        """Add a list of edges.

        Parameters
        ----------
        edges_for_adding : list of 2-element tuple
            The edges for adding. Each element is a (u, v) tuple, and u, v are
            two ends of the edge.

        edges_attr : list of dict, optional
            The corresponding attributes for each edge in *edges_for_adding*.

        Examples
        --------
        Add a list of edges into *G*

        >>> G.add_edges([
        ...     (1, 2),
        ...     (3, 4),
        ...     ('Jack', 'Tom')
        ... ])

        Add edge with attributes, for example, edge weight,

        >>> G.add_edges([(1,2), (2, 3)], edges_attr=[
        ...     {
        ...         'weight': 20
        ...     },
        ...     {
        ...         'weight': 15
        ...     }
        ... ])

        """
        self._prepare_topology_write()
        self._add_edges_with_attrs(edges_for_adding, edges_attr)

    def _build_edge_pairs(self, edges, data):
        """Use the tuple reader with a separate, optional attribute column."""
        if (
            type(edges) not in (tuple, list)
            or len(edges) < 64
            or (len(edges) < 8192 and "cpp_easygraph" not in sys.modules)
            or (data is not None and type(data) not in (tuple, list))
            or (type(self) is not Graph and type(self) is not eg.DiGraph)
            or self.edge_attr_dict_factory is not dict
            or self.adjlist_inner_dict_factory is not dict
            or self.node_attr_dict_factory is not dict
            or type(self._node_index) is not dict
            or type(self._node) is not dict
            or type(self._adj) is not dict
        ):
            return False
        from ._native_graphs import _cpp

        build = getattr(_cpp, "_graph_build_pairs", None)
        factory = getattr(_cpp, "_GraphAttributeFactory", None)
        if build is None or factory is None:
            return False
        nodes, adj = self._node, self._adj
        before = len(nodes)
        reverse = self._pred if self.is_directed() else adj
        loops = self._raw_selfloop_dict if reverse is adj else None
        if type(reverse) is not dict:
            return False
        if data is not None and before:
            patch = getattr(_cpp, "_graph_edit_pairs", None)
            limit = _group_limit(self) if _has_edge_observer(self) else 0
            if patch is not None and limit is not None:
                changed = patch(
                    adj,
                    reverse,
                    edges,
                    data,
                    _CacheAwareEdgeAttrDict,
                    weakref.ref(self),
                    limit,
                    (),
                )
                if changed is not None:
                    return _EdgeChanges(changed)
        if _has_edge_observer(self) or len(edges) < 1024 or before > 4 * len(edges):
            return False
        if not build(
            nodes,
            adj,
            reverse,
            edges,
            data,
            factory(_CacheAwareEdgeAttrDict, weakref.ref(self)),
            loops,
        ):
            return False
        if loops:
            self.extra_selfloop = True
        if len(nodes) != before:
            from itertools import islice

            # Unlike add_edges_from, this API assigns an insertion ID to
            # every new vertex. Existing labels retain their original IDs.
            number = self._id
            index = self._node_index
            for node in islice(nodes, before, None):
                index[node] = number
                number += 1
            self._id = number
        return True

    def _add_edges_with_attrs(self, edges_for_adding, edges_attr):
        if edges_attr is None:
            edges_attr = []
        if not len(edges_attr) == 0:  # Edges attributes included in input
            assert len(edges_for_adding) == len(
                edges_attr
            ), "Edges and Attributes lists must have same length."
        else:
            edges_attr = None

        edited = len(edges_for_adding) > 0
        try:
            change = self._build_edge_pairs(edges_for_adding, edges_attr)
        except BaseException:
            self._clear_cache()
            raise
        if change is not False:
            self._clear_cache()
            if type(change) is _EdgeChanges:
                _notify_state_mutation(self, change, change.keys())
            return
        publish_each = (
            _has_edge_observer(self) or self.edge_attr_dict_factory is not dict
        )
        try:
            for i in range(len(edges_for_adding)):
                try:
                    edge = edges_for_adding[i]
                    data = {} if edges_attr is None else edges_attr[i]
                    if len(edge) != 2:
                        raise AssertionError(
                            "Edge tuple {} must be 2-tuple.".format(edge)
                        )
                    change = self._add_one_edge(edge[0], edge[1], data)
                except Exception as err:
                    print(err)
                    change = None
                if change is not _EDITED_ATTRIBUTES:
                    if publish_each:
                        self._clear_cache()
                    else:
                        edited = False
        except BaseException:
            self._clear_cache()
            raise
        if not edited:
            self._clear_cache()

    def add_edges_from(self, ebunch_to_add, **attr):
        """Add all the edges in ebunch_to_add.

        Parameters
        ----------
        ebunch_to_add : container of edges
            Each edge given in the container will be added to the
            graph. The edges must be given as 2-tuples (u, v) or
            3-tuples (u, v, d) where d is a dictionary containing edge data.
        attr : keyword arguments, optional
            Edge data (or labels or objects) can be assigned using
            keyword arguments.

        See Also
        --------
        add_edge : add a single edge
        add_weighted_edges_from : convenient way to add weighted edges

        Notes
        -----
        Adding the same edge twice has no effect but any edge data
        will be updated when each duplicate edge is added.

        Edge attributes specified in an ebunch take precedence over
        attributes specified via keyword arguments.

        Examples
        --------
        >>> G = eg.Graph()  # or DiGraph, MultiGraph, MultiDiGraph, etc
        >>> G.add_edges_from([(0, 1), (1, 2)])  # using a list of edge tuples
        >>> e = zip(range(0, 3), range(1, 4))
        >>> G.add_edges_from(e)  # Add the path graph 0-1-2-3

        Associate data to edges

        >>> G.add_edges_from([(1, 2), (2, 3)], weight=3)
        >>> G.add_edges_from([(3, 4), (1, 4)], label="WN2898")
        """
        self._prepare_topology_write()
        self._add_edge_batch(ebunch_to_add, attr, self._adj, type(self) is Graph)

    def _update_edge_attrs(self, attrs, *updates):
        """Populate new attributes before notifying observers of the edge."""
        new = attrs is None
        if new:
            factory = self.edge_attr_dict_factory
            if (
                factory is not dict
                and type(self)._new_edge_attr_dict is Graph._new_edge_attr_dict
            ):
                # Reverse views use the underlying graph's bound factory.
                owner = getattr(self._new_edge_attr_dict, "__self__", self)
                return bind_factory_mapping(factory(), owner, *updates)
            attrs = self._new_edge_attr_dict()
        for data in updates:
            if new and type(attrs) is _CacheAwareEdgeAttrDict:
                dict.update(attrs, data)
            else:
                attrs.update(data)
        if new and isinstance(attrs, _FactoryTrackedMixin):
            attrs._bind_owner(self)
        return attrs

    def _add_edge_batch(self, edges, attr, reverse, standard, weight_key=()):
        """Write both adjacency indices and publish the topology change once.

        A generator can inspect the partially constructed graph. Publish each
        completed edge before resuming it, including when the attributes are
        empty. Always invalidate a partially successful batch on error.
        """
        adj, nodes = self._adj, self._node
        membership = nodes if reverse is adj else adj
        pred = None if reverse is adj else reverse
        loops = getattr(self, "_raw_selfloop_dict", None) if reverse is adj else None
        custom_factory = self.edge_attr_dict_factory is not dict
        ordinary = standard and not custom_factory
        # A custom factory can read derived state between list entries too.
        stream = custom_factory or type(edges) not in (list, tuple)
        observed = _has_edge_observer(self)
        # The usual loop can publish exact weight patches until it encounters
        # a structural write. No pre-scan, even for mixed or invalid batches.
        edits = (
            ordinary
            and not stream
            and bool(edges)
            and observed
            and type(adj) is type(reverse) is dict
            and self.adjlist_inner_dict_factory is dict
        )
        published = False
        empty = {} if ordinary else None
        invalidate = self._clear_cache
        inner, new_node = self.adjlist_inner_dict_factory, self.node_attr_dict_factory
        try:
            if ordinary:
                # Weak references may be shared by every attribute mapping
                # in this batch. The owner is never retained by an edge.
                owner = weakref.ref(self)

                def new_attributes():
                    attrs = dict.__new__(_CacheAwareEdgeAttrDict)
                    attrs._owner_ref = owner
                    return attrs

                simple = (
                    inner is dict
                    and new_node is dict
                    and type(nodes) is type(adj) is type(reverse) is dict
                )
                if (
                    simple
                    and edits
                    and not attr
                    and len(edges) >= 64
                    and "cpp_easygraph" in sys.modules
                ):
                    from ._native_graphs import _cpp

                    patch = getattr(_cpp, "_graph_edit_pairs", None)
                    limit = _group_limit(self)
                    if patch is not None and limit is not None:
                        changed = patch(
                            adj,
                            reverse,
                            edges,
                            None,
                            _CacheAwareEdgeAttrDict,
                            owner,
                            limit,
                            weight_key,
                        )
                        if changed is not None:
                            published = True
                            invalidate()
                            _notify_state_mutation(
                                self, _EdgeChanges(changed), changed.keys()
                            )
                            return
                bulk = simple and not stream and not observed and len(edges) >= 1024
                if bulk and len(nodes) <= 4 * len(edges):
                    from ._native_graphs import _cpp

                    build = getattr(_cpp, "_graph_build_rows", None)
                    factory = getattr(_cpp, "_GraphAttributeFactory", None)
                    if build is not None and build(
                        nodes,
                        adj,
                        reverse,
                        edges,
                        attr,
                        weight_key,
                        (
                            factory(_CacheAwareEdgeAttrDict, owner)
                            if factory
                            else new_attributes
                        ),
                        loops,
                    ):
                        return

                # A concrete list may append to populated rows. Numeric matrices
                # can iterate by column, preserving NumPy scalar types and strides.
                # Keep the normal Python loop for observed weight-only batches.
                list_batch = bulk and not nodes and type(edges[0]) is list
                bulk = list_batch or (bulk and type(edges[0]) is tuple)
                matrix_type = None
                if (
                    simple
                    and stream
                    and _edge_matrix(edges, weight_key)
                    and not observed
                ):
                    bulk = True
                    # A weighted table often promotes both endpoint columns
                    # to the dtype of its fractional costs. Preserve those
                    # NumPy scalars, including in noncontiguous columns.
                    # A plain numeric array cannot observe the graph
                    # between rows, even with the Python-only reader.
                    stream = False
                    matrix_type = edges.dtype.type
                    if len(edges) >= 8192:
                        from ._native_graphs import _cpp

                        build = getattr(_cpp, "_graph_matrix_prefix", None)
                        factory = getattr(_cpp, "_GraphAttributeFactory", None)
                        if build and factory:
                            done = build(
                                nodes,
                                adj,
                                reverse,
                                tuple(edges.T),
                                attr,
                                weight_key,
                                factory(_CacheAwareEdgeAttrDict, owner),
                                loops,
                            )
                            if done == len(edges):
                                return
                            if done:
                                edges = edges[done:]
                    edges = zip(*edges.T)
                if bulk or (simple and type(edges) in (zip, map, GeneratorType)):

                    def stream_records(records):
                        if not bulk:
                            # Never read ahead. A generator can inspect the graph
                            # between yields, including after a partial failure.
                            for _ in range(512):
                                try:
                                    edge = next(records)
                                except StopIteration:
                                    return
                                yield edge
                        from ._native_graphs import _cpp

                        consume = getattr(_cpp, "_graph_stream_rows", None)
                        if consume is not None:
                            numpy = sys.modules.get("numpy")
                            if matrix_type is not None:
                                types = (matrix_type,)
                            elif numpy is not None:
                                types = tuple(
                                    getattr(numpy, name, None)
                                    for name in ("int32", "int64", "uint32", "uint64")
                                )
                            else:
                                types = ()
                            # The finally block publishes a completed batch.
                            # An iterator needs a notification for every item.
                            factory = getattr(_cpp, "_GraphAttributeFactory", None)
                            notify = invalidate
                            if bulk:
                                notify = None if factory else lambda: None
                            elif loops is not None:
                                # Native rows commit the loop before this callback.
                                def notify():
                                    if loops:
                                        self.extra_selfloop = True
                                    invalidate()

                            pending = consume(
                                nodes,
                                adj,
                                reverse,
                                records,
                                attr,
                                weight_key,
                                (
                                    factory(_CacheAwareEdgeAttrDict, owner)
                                    if factory
                                    else new_attributes
                                ),
                                loops,
                                _CacheAwareEdgeAttrDict,
                                notify,
                                types,
                            )
                            if pending is None:
                                return
                            if list_batch and pending and loops:
                                self.extra_selfloop = True
                            yield from pending
                        # Closing this wrapper after an error must not close
                        # the caller's generator or consume another item.
                        for remaining in records:
                            yield remaining

                    edges = stream_records(iter(edges))
            for edge in edges:
                if weight_key:
                    u, v, value = edge
                    data = empty
                elif len(edge) == 3:
                    u, v, data = edge
                elif len(edge) == 2:
                    u, v = edge
                    data = empty if ordinary else {}
                else:
                    raise EasyGraphError(
                        f"Edge tuple {edge} must be a 2-tuple or 3-tuple."
                    )
                # Reject None before creating either endpoint of this record.
                if u is None or v is None:
                    raise ValueError("None cannot be a node")
                if u not in membership:
                    self._add_node_rows(u, adj, pred)
                if v not in membership:
                    self._add_node_rows(v, adj, pred)
                row = adj[u]
                attrs = row.get(v)
                new = attrs is None
                direct = (
                    ordinary
                    and type(data) is dict
                    and (attrs is None or type(attrs) is _CacheAwareEdgeAttrDict)
                )
                if edits:
                    if (
                        direct
                        and attrs is not None
                        and attrs._owner_ref is not None
                        and attrs._owner_ref() is self
                        and reverse[v].get(u) is attrs
                    ):
                        changes = {weight_key[0]: value} if weight_key else data
                        if attr:
                            changes = {**attr, **changes}
                        attrs.update(changes)
                        continue
                    edits = False
                if direct:
                    if attrs is None:
                        attrs = new_attributes()
                    if attr:
                        dict.update(attrs, attr)
                    if weight_key:
                        dict.__setitem__(attrs, weight_key[0], value)
                    elif data:
                        dict.update(attrs, data)
                else:
                    attrs = self._update_edge_attrs(
                        attrs, attr, {weight_key[0]: value} if weight_key else data
                    )
                opposite = reverse[v]
                _link_edge(row, v, opposite, u, attrs, new)
                if loops is not None and opposite is row and (u is v or u == v):
                    loops[u] = attrs
                    self.extra_selfloop = True
                if stream or observed:
                    invalidate()
            published = observed or stream
        finally:
            if loops:
                self.extra_selfloop = True
            if not published:
                self._clear_cache()

    def add_weighted_edges_from(self, ebunch_to_add, weight="weight", **attr):
        """Add weighted edges in `ebunch_to_add` with specified weight attr

        Parameters
        ----------
        ebunch_to_add : container of edges
            Each edge given in the list or container will be added
            to the graph. The edges must be given as 3-tuples (u, v, w)
            where w is a number.
        weight : string, optional (default= 'weight')
            The attribute name for the edge weights to be added.
        attr : keyword arguments, optional (default= no attributes)
            Edge attributes to add/update for all edges.

        See Also
        --------
        add_edge : add a single edge
        add_edges_from : add multiple edges

        Notes
        -----
        Adding the same edge twice for Graph/DiGraph simply updates
        the edge data. For MultiGraph/MultiDiGraph, duplicate edges
        are stored.

        Examples
        --------
        >>> G = eg.Graph()  # or DiGraph, MultiGraph, MultiDiGraph, etc
        >>> G.add_weighted_edges_from([(0, 1, 3.0), (1, 2, 7.5)])
        """
        self._prepare_topology_write()
        if type(weight) in (str, int) and self.edge_attr_dict_factory is dict:
            from easygraph.classes.directed_graph import DiGraph

            if type(self) in (Graph, DiGraph):
                reverse = self._adj if type(self) is Graph else self._pred
                self._add_edge_batch(ebunch_to_add, attr, reverse, True, (weight,))
                return
        self.add_edges_from(((u, v, {weight: d}) for u, v, d in ebunch_to_add), **attr)

    def add_edges_from_file(self, file, weighted=False):
        """Append a whitespace- or comma-separated edge list in file order.

        Endpoints stay strings. When weighted, the third field must parse as
        a float. Incomplete records and malformed weights are skipped. Extra
        fields are ignored, as in the original line-at-a-time reader.
        """
        from easygraph.classes.directed_graph import DiGraph

        # Limit temporary records. Never intern application strings globally.
        # A small per-batch table shares repeated endpoint labels locally.
        batch = type(self) in (Graph, DiGraph) and self.edge_attr_dict_factory is dict
        append = self.add_weighted_edges_from if weighted else self.add_edges_from
        edges, names = [], {}
        with open(file, "r") as lines:
            for line in lines:
                fields = line.replace(",", " ").split()
                if len(fields) < (3 if weighted else 2):
                    continue
                u, v = fields[0], fields[1]
                if weighted:
                    try:
                        value = float(fields[2])
                    except ValueError:
                        continue
                if not batch:
                    if weighted:
                        self.add_edge(u, v, weight=value)
                    else:
                        self.add_edge(u, v)
                    continue
                u = names.setdefault(u, u)
                v = names.setdefault(v, v)
                edges.append((u, v, value) if weighted else (u, v))
                if len(edges) == 1 << 16:
                    append(edges)
                    edges.clear()
                    names.clear()
        if edges:
            append(edges)

    def remove_nodes_from(self, nodes):
        """Remove multiple nodes.

        Parameters
        ----------
        nodes : iterable container
            A container of nodes (list, dict, set, etc.).  If a node
            in the container is not in the graph it is silently
            ignored.

        See Also
        --------
        remove_node

        Examples
        --------
        >>> G = eg.path_graph(3)  # or DiGraph, MultiGraph, MultiDiGraph, etc
        >>> e = list(G.nodes)
        >>> e
        [0, 1, 2]
        >>> G.remove_nodes_from(e)
        >>> list(G.nodes)
        []

        """
        self._prepare_topology_write()
        adj = self._adj
        pred = self._pred if self.is_directed() else adj
        stream = type(nodes) not in (list, tuple, range, set, dict)
        try:
            for node in nodes:
                if node not in self._node:
                    continue
                del self._node[node]
                # The undirected loop went away with the popped row. For
                # a directed loop, remove its predecessor entry here too.
                for other in adj.pop(node):
                    row = pred.get(other)
                    if row is not None:
                        del row[node]
                if pred is not adj:
                    for other in pred.pop(node):
                        del adj[other][node]
                elif hasattr(self, "_raw_selfloop_dict"):
                    self._raw_selfloop_dict.pop(node, None)
                self._node_index.pop(node, None)
                if stream:
                    self._clear_cache()
        finally:
            self._clear_cache()

    def _add_one_edge(self, u_of_edge, v_of_edge, edge_attr: dict = {}):
        u, v = u_of_edge, v_of_edge
        if u is None or v is None:
            raise AssertionError("Nodes can not be None.")
        if u not in self._node:
            self._add_one_node(u)
        if v not in self._node:
            self._add_one_node(v)
        # add the edge
        adj = self._adj
        # Distinct labels need not have a scalar equality comparison.
        # The two rows coincide exactly for a self-loop.
        row, opposite = adj[u], adj[v]
        datadict = row.get(v)
        new = datadict is None
        if (
            datadict is None
            and type(self) is Graph
            and type(edge_attr) is dict
            and self.edge_attr_dict_factory is dict
        ):
            datadict = dict.__new__(_CacheAwareEdgeAttrDict)
            datadict._owner_ref = weakref.ref(self)
            if edge_attr:
                dict.update(datadict, edge_attr)
        elif (
            type(self) is Graph
            and type(datadict) is _CacheAwareEdgeAttrDict
            and type(edge_attr) is dict
            and self.edge_attr_dict_factory is dict
            and datadict._owner_ref is not None
            and datadict._owner_ref() is self
            and opposite.get(u) is datadict
        ):
            if row is opposite:
                self.extra_selfloop = True
                self._raw_selfloop_dict[u] = datadict
            keys = tuple(edge_attr)
            dict.update(datadict, edge_attr)
            datadict._invalidate(keys)
            return _EDITED_ATTRIBUTES
        else:
            datadict = self._update_edge_attrs(datadict, edge_attr)
        _link_edge(row, v, opposite, u, datadict, new)
        if row is opposite:
            self.extra_selfloop = True
            self._raw_selfloop_dict[u] = datadict

    def remove_node(self, node_to_remove):
        """Remove one node from your graph.

        Parameters
        ----------
        node_to_remove : object
            The node you want to remove.

        See Also
        --------
        remove_nodes

        Examples
        --------
        Remove node *Jack* from *G*

        >>> G.remove_node('Jack')

        """
        self._prepare_topology_write()
        adj = self._adj
        try:
            neighbors = list(adj[node_to_remove])
            del self._node[node_to_remove]
        except KeyError:  # Node not exists in self
            raise EasyGraphError(
                f"No node {node_to_remove!r} in graph. Use remove_nodes_from to ignore"
                " absent nodes."
            ) from None
        for neighbor in neighbors:  # Remove edges with other nodes
            del adj[neighbor][node_to_remove]
        del adj[node_to_remove]  # Remove this node
        self._raw_selfloop_dict.pop(node_to_remove, None)
        self._node_index.pop(node_to_remove, None)
        self._clear_cache()

    def remove_nodes(self, nodes_to_remove: list):
        """Remove each requested node once.

        An unknown label raises EasyGraphError before the first removal.
        Use remove_nodes_from to skip missing nodes.

        Parameters
        ----------
        nodes_to_remove : list of object
            The list of nodes you want to remove.

        See Also
        --------
        remove_node

        Examples
        --------
        Remove node *[1, 2, 'a', 'b']* from *G*

        >>> G.remove_nodes([1, 2, 'a', 'b'])

        """
        labels = dict.fromkeys(nodes_to_remove)
        for node in labels:
            if node not in self._node:
                raise EasyGraphError(
                    f"No node {node!r} in graph. Use remove_nodes_from to ignore absent"
                    " nodes."
                )
        self.remove_nodes_from(labels)

    def remove_edge(self, u, v):
        """Remove one edge or raise EdgeNotFound if it is absent.

        Use remove_edges_from([(u, v)]) to ignore an absent edge.

        Parameters
        ----------
        u : object
            One end of the edge.

        v : object
            The other end of the edge.

        See Also
        --------
        remove_edges

        Examples
        --------
        Remove edge (1,2) from *G*

        >>> G.remove_edge(1,2)

        """
        self._materialize_lazy_edges()
        try:
            row = self._adj[u]
            del row[v]
        except KeyError:
            raise EdgeNotFound(u, v) from None
        opposite = self._adj[v]
        if row is not opposite:
            del opposite[u]
        else:
            self._raw_selfloop_dict.pop(u, None)
        self._clear_cache()

    def remove_edges(self, edges_to_remove):
        """Remove edge pairs in order, stopping at the first missing edge.

        Earlier removals remain in effect if this raises EdgeNotFound.
        Use remove_edges_from to skip missing pairs.

        Examples
        --------
        >>> G.remove_edges([('Jack', 'Mary'), ('Mary', 'Tom')])
        """
        if type(self) is Graph:
            return self._remove_simple_edges(edges_to_remove, strict=True)
        for edge in edges_to_remove:
            u, v = edge[:2]
            self.remove_edge(u, v)
        self._clear_cache()

    def remove_edges_from(self, ebunch):
        """Remove existing edges, ignoring absent pairs and extra edge data.

        Unlike remove_edges, a missing edge does not interrupt the batch.
        """
        self._remove_simple_edges(ebunch, strict=False)

    def _remove_simple_edges(self, ebunch, *, strict):
        directed = self.is_directed()
        if not directed:
            self._prepare_topology_write()
        adj = self._adj
        reverse = self._pred if directed else adj
        stream = type(ebunch) not in (list, tuple, set, dict)
        # A generator can fail after yielding valid pairs. Invalidate any
        # previous host and device views even when only a prefix was removed.
        try:
            for edge in ebunch:
                u, v = edge[:2]
                try:
                    row = adj[u]
                    del row[v]
                except KeyError:
                    if strict:
                        raise EdgeNotFound(u, v) from None
                    continue
                opposite = reverse[v]
                if directed or row is not opposite:
                    del opposite[u]
                else:
                    self._raw_selfloop_dict.pop(u, None)
                if stream:
                    self._clear_cache()
        finally:
            self._clear_cache()

    def has_node(self, node):
        """Returns whether a node exists

        Parameters
        ----------
        node

        Returns
        -------
        Bool : True (exist) or False (not exists)

        """
        return node in self

    def get_edge_data(self, u, v, default=None):
        """Return the live attributes of edge (u, v), or default if absent.

        Editing the returned mapping invalidates cached computations just
        like editing G[u][v]. An existing unweighted edge may have an
        empty mapping.
        """
        adj = self.adj
        try:
            row = adj.get(u)
            return default if row is None else row.get(v, default)
        except (KeyError, TypeError):
            return default

    def has_edge(self, u, v):
        """Returns whether an edge exists

        Parameters
        ----------
        u : start node

        v: end node

        Returns
        -------
        Bool : True (exist) or False (not exists)

        """
        adj = self._adj
        try:
            return v in adj[u]
        except (KeyError, TypeError):
            return False

    def number_of_nodes(self):
        """Returns the number of nodes.

        Returns
        -------
        number_of_nodes : int
            The number of nodes.
        """
        return len(self._node)

    def is_directed(self):
        """Returns True if graph is a directed_graph, False otherwise."""
        return False

    def is_multigraph(self):
        """Returns True if graph is a multigraph, False otherwise."""
        return False

    def _copy_features_to(self, graph):
        graph.device = self.device
        memo = {id(self): graph}
        if "torch" in sys.modules:
            _prepare_feature_copy(self._ndata, memo, set())
        graph._ndata = deepcopy(self._ndata, memo)

    def _copy_simple_graph(self, directed):
        """Copy each edge mapping once and keep both adjacency orders."""
        graph = self.__class__()
        graph.graph.update(self.graph)
        self._copy_features_to(graph)
        graph._node = {node: dict(data) for node, data in self._node.items()}
        graph._node_index = {u: i for i, u in enumerate(graph._node)}
        graph._id = len(graph._node)
        clone = None
        if len(self._node) >= 1024:
            from ._native_graphs import _cpp

            build = getattr(_cpp, "_graph_clone_edges", None)
            if build is not None:
                owner = weakref.ref(graph)

                def edge_attributes():
                    attrs = dict.__new__(_CacheAwareEdgeAttrDict)
                    attrs._owner_ref = owner
                    return attrs

                factory = getattr(_cpp, "_GraphAttributeFactory", None)
                clone = build(
                    self._adj,
                    self._pred if directed else None,
                    _CacheAwareEdgeAttrDict,
                    (
                        factory(_CacheAwareEdgeAttrDict, owner)
                        if hasattr(factory, "create")
                        else edge_attributes
                    ),
                )
        if clone is None:
            adj = graph._adj
            for u, row in self._adj.items():
                copied = adj[u] = {}
                for v, data in row.items():
                    opposite = None if directed else adj.get(v)
                    if opposite is not None and opposite is not copied:
                        copied[v] = opposite[u]
                    else:
                        copied[v] = _CacheAwareEdgeAttrDict(graph, data)
            if directed:
                graph._pred = {
                    v: {u: adj[u][v] for u in row} for v, row in self._pred.items()
                }
        else:
            graph._adj = adj = clone[0]
            if directed:
                graph._pred = clone[1]
        if not directed:
            graph.extra_selfloop = self.extra_selfloop
            graph._raw_selfloop_dict = {
                u: adj[u][u]
                for u in self._raw_selfloop_dict
                if u in adj and u in adj[u]
            }
        return graph

    def copy(self):
        """Return a deep copy of the graph.

        Returns
        -------
        copy : easygraph.Graph
            A deep copy of the original graph.

        Examples
        --------
        *G2* is a deep copy of *G1*

        >>> G2 = G1.copy()

        """
        self._materialize_lazy_edges()
        if (
            (type(self) is Graph or type(self) is eg.DiGraph)
            and self.edge_attr_dict_factory is dict
            and self.node_attr_dict_factory is dict
            and self.node_dict_factory is dict
            and self.adjlist_inner_dict_factory is dict
            and self.adjlist_outer_dict_factory is dict
        ):
            return self._copy_simple_graph(directed=self.is_directed())
        return self._mapped_graph(dict.fromkeys(self._node), relabel=False)

    def nodes_subgraph(self, from_nodes, *, strict=False):
        """Return an independent subgraph in the order nodes were requested.

        Duplicate labels count once. Missing nodes give one warning and
        are skipped. With strict=True a missing node raises NodeNotFound.

        Examples
        --------
        >>> G = eg.Graph()
        >>> G.add_edges([(1, 2), (2, 3), (2, 4)])
        >>> list(G.nodes_subgraph([3, 2, 2]))
        [3, 2]
        """
        from easygraph.functions._node_checks import selected_nodes

        if not self.is_directed():
            self._materialize_lazy_edges()
        selection = selected_nodes(self._node, from_nodes, strict)
        return self._mapped_graph(selection, relabel=False)

    def _mapped_graph(self, selection, *, relabel):
        """Build an independent induced graph, optionally changing node IDs.

        The selection determines node order. Each adjacency keeps its own
        insertion order. Both orientations of an edge share one attribute
        mapping bound to the new graph.
        """
        rows = self.adj
        graph = self.__class__()
        self._copy_edge_attr_factory_to(graph)
        graph.graph.update(self.graph)
        directed = self.is_directed()
        multi = self.is_multigraph()
        # Full copies pass dict.fromkeys(nodes). A subset or permutation
        # cannot reuse a feature matrix indexed by the original positions.
        if (
            not relabel
            and len(selection) == len(self._node)
            and all(value is None for value in selection.values())
        ):
            self._copy_features_to(graph)
        # Respect subclass insertion hooks, which can maintain additional state.
        if type(self) is not Graph:
            if multi:
                base = eg.MultiDiGraph if directed else eg.MultiGraph
            else:
                base = eg.DiGraph if directed else Graph
            cls = type(self)
            if (
                cls.add_node is not base.add_node
                or cls.add_edge is not base.add_edge
                or cls._add_one_node is not base._add_one_node
                or cls._add_one_edge is not base._add_one_edge
            ):
                return self._insert_selection(graph, selection, relabel, rows)
        vertices = graph._node
        for i, (u, new) in enumerate(selection.items()):
            node = new if relabel else u
            attrs = graph.node_attr_dict_factory()
            attrs.update(self._node[u])
            vertices[node] = attrs
            graph._node_index[node] = i
        graph._id = len(vertices)

        if (
            not multi
            and len(vertices) >= 256
            and graph.edge_attr_dict_factory is dict
            and graph.adjlist_inner_dict_factory is dict
            and graph.adjlist_outer_dict_factory is dict
            and type(rows) is dict
            and (not directed or type(self._pred) is dict)
        ):
            from ._native_graphs import _cpp

            select = getattr(_cpp, "_graph_mapped_edges", None)
            if select is not None:
                picked = select(
                    rows,
                    self._pred if directed else None,
                    selection,
                    relabel,
                    _CacheAwareEdgeAttrDict,
                    weakref.ref(graph),
                )
                if picked is not None:
                    graph._adj = picked[0]
                    if directed:
                        graph._pred = picked[1]
                    else:
                        graph._raw_selfloop_dict = {
                            u: row[u] for u, row in picked[0].items() if u in row
                        }
                        graph.extra_selfloop = bool(graph._raw_selfloop_dict)
                    return graph

        copy_edge = graph._new_edge_attr_dict
        if not multi and graph.edge_attr_dict_factory is dict:
            owner = weakref.ref(graph)

            def copy_edge(data):
                attrs = dict.__new__(_CacheAwareEdgeAttrDict)
                attrs._owner_ref = owner
                if data:
                    dict.update(attrs, data)
                return attrs

        def small_row(row):
            # A selected hub can have millions of unselected neighbors.
            # With zero or one match there is no row order to recover.
            match = {}
            for key in selection:
                if key in row:
                    if match:
                        return row
                    match[key] = row[key]
            return match

        probe_limit = 12 * len(selection)
        adj = graph._adj
        for u, new in selection.items():
            node = new if relabel else u
            row = graph.adjlist_inner_dict_factory()
            source = rows[u]
            if len(source) > probe_limit:
                source = small_row(source)
            for v, data in source.items():
                if v not in selection:
                    continue
                neighbor = selection[v] if relabel else v
                if not directed and neighbor in adj:
                    row[neighbor] = adj[neighbor][node]
                elif multi:
                    keys = graph.edge_key_dict_factory()
                    for key, values in data.items():
                        keys[key] = copy_edge(values)
                    row[neighbor] = keys
                else:
                    row[neighbor] = copy_edge(data)
            adj[node] = row
            if not directed and not multi and node in row:
                graph._raw_selfloop_dict[node] = row[node]
                graph.extra_selfloop = True
        if directed:
            for v, new in selection.items():
                node = new if relabel else v
                incoming = graph.adjlist_inner_dict_factory()
                source = self._pred[v]
                if len(source) > probe_limit:
                    source = small_row(source)
                for u in source:
                    if u in selection:
                        p = selection[u] if relabel else u
                        incoming[p] = adj[p][node]
                graph._pred[node] = incoming
        return graph

    def _insert_selection(self, graph, selection, relabel, rows):
        """Keep insertion hooks while supporting non-keyword attribute keys."""

        def split(attrs, reserved):
            kwargs, rest = {}, {}
            for key, value in attrs.items():
                if isinstance(key, str) and key != "self" and key not in reserved:
                    kwargs[key] = value
                else:
                    rest[key] = value
            return kwargs, rest

        directed = self.is_directed()
        multi = self.is_multigraph()
        avoid = (
            ("u_for_edge", "v_for_edge", "key") if multi else ("u_of_edge", "v_of_edge")
        )
        for u, new in selection.items():
            node = new if relabel else u
            attrs, rest = split(self._node[u], ("node_for_adding",))
            graph.add_node(node, **attrs)
            if rest:
                graph.nodes[node].update(rest)
        seen = set()
        for u, new in selection.items():
            node = new if relabel else u
            for v, data in rows[u].items():
                if v not in selection or (not directed and v in seen):
                    continue
                nbr = selection[v] if relabel else v
                for key, attrs in data.items() if multi else ((None, data),):
                    kwargs, rest = split(attrs, avoid)
                    if multi:
                        graph.add_edge(node, nbr, key=key, **kwargs)
                    else:
                        graph.add_edge(node, nbr, **kwargs)
                    if rest:
                        target = graph[node][nbr]
                        (target[key] if multi else target).update(rest)
            if not directed:
                seen.add(u)
        return graph

    def ego_subgraph(self, center):
        """Returns an ego network graph of a node.

        Parameters
        ----------
        center : object
            The center node of the ego network graph

        Returns
        -------
        ego_subgraph : easygraph.Graph
            The ego network graph of *center*.


        Examples
        --------
        >>> G = eg.Graph()
        >>> G.add_edges([
        ...     ('Jack', 'Maria'),
        ...     ('Maria', 'Andy'),
        ...     ('Jack', 'Tom')
        ... ])
        >>> G.ego_subgraph(center='Jack')
        """
        neighbors_of_center = list(self.all_neighbors(center))
        if center in self:
            neighbors_of_center.append(center)
        return self.nodes_subgraph(from_nodes=neighbors_of_center)

    def to_index_node_graph(self, begin_index=0):
        """Return a graph with node indices and independent attribute mappings.

        Considering that the nodes of your graph may be any possible hashable Python object,
        you can get an isomorphic graph of the original one, with each node switched to its index.

        Parameters
        ----------
        begin_index : int
            The begin index of the index graph.

        Returns
        -------
        G : easygraph.Graph
            Deep copy of graph, with each node switched to its index.

        index_of_node : dict
            Index of node

        node_of_index : dict
            Node of index

        Examples
        --------
        The following method returns this isomorphic graph and index-to-node dictionary
        as well as node-to-index dictionary.

        >>> G = eg.Graph()
        >>> G.add_edges([
        ...     ('Jack', 'Maria'),
        ...     ('Maria', 'Andy'),
        ...     ('Jack', 'Tom')
        ... ])
        >>> G_index_graph, index_of_node, node_of_index = G.to_index_node_graph()

        """
        self._materialize_lazy_edges()
        index_of_node = {u: i + begin_index for i, u in enumerate(self._node)}
        node_of_index = {i: u for u, i in index_of_node.items()}
        if len(node_of_index) != len(index_of_node):
            raise ValueError("Node indices must be distinct")
        graph = self._mapped_graph(index_of_node, relabel=True)
        return graph, index_of_node, node_of_index

    def _clear_cache(self):
        r"""Clear the cache."""
        try:
            self._mutation_generation += 1
        except AttributeError:
            # Graphs restored from older pickles may omit a generation.
            self._mutation_generation = 1
        self.cache = {}
        _notify_state_mutation(self)

    def to_directed_class(self):
        """Returns the class to use for empty directed copies.

        If you subclass the base classes, use this to designate
        what directed class to use for `to_directed()` copies.
        """
        return eg.DiGraph

    def to_directed(self):
        """Creates and returns a directed graph from self.

        Returns
        -------
        G : DiGraph
            A directed graph with identical name and nodes. Each undirected
            edge (u, v, data) in the original graph is replaced by two directed
            edges (u, v, data) and (v, u, data).

        Notes
        -----
        This function returns a deepcopy of the original graph, including
        all nodes, edges, and graph. As a result, it fully duplicates
        the data and references in the original graph.

        This function differs from D=DiGraph(G) which returns a
        shallow copy.

        For more details on shallow and deep copies, refer to the
        Python `copy` module: https://docs.python.org/3/library/copy.html.

        Warning: If the original graph is a subclass of `Graph` using
        custom dict-like objects for its data structure, those customizations
        will not be preserved in the `DiGraph` created by this function.

        Examples
        --------
        Converting an undirected graph to a directed graph:

        >>> G = eg.Graph()  # or MultiGraph, etc
        >>> G.add_edge(0, 1)
        >>> H = G.to_directed()
        >>> list(H.edges)
        [(0, 1), (1, 0)]

        Creating a deep copy of an already directed graph:

        >>> G = eg.DiGraph()  # or MultiDiGraph, etc
        >>> G.add_edge(0, 1)
        >>> H = G.to_directed()
        >>> list(H.edges)
        [(0, 1)]
        """
        graph_class = self.to_directed_class()

        G = graph_class()
        G.graph.update(deepcopy(self.graph))
        G.add_nodes_from((n, deepcopy(d)) for n, d in self._node.items())
        G.add_edges_from(
            (u, v, deepcopy(data))
            for u, nbrs in self.adj.items()
            for v, data in nbrs.items()
        )
        return G

    def run(self, sequence="w1", **options):
        """Run one function, a sequence or a preset on this graph.

        Equivalent to ``easygraph.gpu.run(self, sequence, **options)``.
        For example, ``G.run(["bfs", "sssp"], source="A")`` returns a Run.
        Read the last answer with ``result.last("sssp")``. Use
        ``dry_run=True`` for a plan, ``count=2`` to request two GPUs, or
        leave placement automatic. W1 runs PageRank, weak components,
        BFS and shortest paths twice by default. Pass ``cycles=1`` for one pass.
        Operator support, including multigraph limits, follows the public API.
        """
        from ..gpu._pipeline import run

        return run(self, sequence, **options)

    def cpp(self):
        from ._native_graphs import GraphC
        from ._native_graphs import _convert

        return _convert(self, GraphC, standard=type(self) is Graph)


def __getattr__(name):
    # Preserve the historical dotted name and wildcard export for native types.
    if name in ("GraphC", "__all__"):
        from ._native_graphs import GraphC

        globals()["GraphC"] = GraphC
        if name == "__all__":
            return [key for key in globals() if not key.startswith("_")]
        return GraphC
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
