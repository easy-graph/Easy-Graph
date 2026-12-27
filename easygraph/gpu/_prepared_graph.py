"""Shared topology and weight views for synchronous graph requests."""

from functools import lru_cache
from threading import RLock
from weakref import ref

import numpy as np

from easygraph._state_tracking import EdgeChanges
from easygraph._state_tracking import subscribe

from . import _lazy_exports
from ._cooperative_cuda import UnsupportedInput


# DeviceViews never applies a sparse patch larger than 2**20 int32 positions.
_PATCH_BYTES = 4 << 20

__getattr__, __dir__ = _lazy_exports(
    globals(),
    {
        "PlacementHistory": "._placement",
        "DeviceViews": "._retained_views",
    },
)


@lru_cache(maxsize=1)
def _native():
    """A CPU build also provides these optional, order-preserving helpers."""
    try:
        import cpp_easygraph as cpp
    except (ImportError, OSError):
        return None
    return cpp if hasattr(cpp, "_graph_snapshot") else None


def result_list(values):
    """Return owned Python scalars for a host vector, with or without C++."""
    if values.size >= 256:
        convert = getattr(_native(), "_graph_list", None)
        if convert is not None:
            result = convert(values)
            if result is not None:
                return result
    return values.tolist()


def result_mapping(labels, values, *, paths=False, integral=False, index=None):
    """Build a standard EasyGraph dictionary, keeping nonstandard labels."""
    if type(labels) is tuple and len(labels) >= 128:
        native = _native()
        convert = getattr(native, "_graph_values", None)
        if convert is not None:
            if (
                paths
                and len(labels) >= 1024
                and type(index) is dict
                and hasattr(native, "_graph_path_values")
            ):
                result = native._graph_path_values(labels, values, integral, index)
            else:
                result = convert(labels, values, paths, integral)
            if result is not None:
                return result
    if paths:
        valid = ~np.isposinf(values)
        if not valid.all():
            from itertools import compress

            labels, values = compress(labels, memoryview(valid)), values[valid]
    if integral:
        values = values.astype(np.int64)
    return dict(zip(labels, memoryview(values)))


class _UnsupportedWeight(UnsupportedInput):
    """The GPU cannot represent this cost exactly."""


def _double_weight(value, order):
    if type(value) is float or isinstance(value, (np.float32, np.float64)):
        return value
    if isinstance(value, (int, np.integer)) and abs(int(value)) <= 2**53 // max(
        1, order
    ):
        return float(value)
    raise _UnsupportedWeight(
        "Edge weights require arithmetic outside the GPU FP64 range"
    )


def _bulk_adjacency(graph):
    if getattr(graph, "_eggpu_bulk_csr", False):
        from easygraph.classes._csr_view import BulkDiGraph
        from easygraph.classes._csr_view import BulkGraph
        from easygraph.classes._csr_view import _Adjacency
        from easygraph.classes.eggpu_bulk_graph import EGGPUBulkGraph

        # Subclasses may supply different labels or public edge mappings.
        if type(graph) in (EGGPUBulkGraph, BulkGraph, BulkDiGraph) and isinstance(
            graph.adj, _Adjacency
        ):
            return graph.adj


def _bulk_path_params(adj, op, params):
    """A missing bulk column costs one on every arc and needs no upload."""
    if adj is not None and op in ("dijkstra", "sssp", "bellman_ford"):
        weight = params.get("weight", "weight")
        if isinstance(weight, str) and (adj.costs is None or weight != adj.key):
            return dict(params, weight=None)
    return params


class PreparedGraph:
    def __init__(self, original, storage):
        from ._placement import PlacementHistory

        self.storage = storage
        self.placement = PlacementHistory()
        self.key = object()
        self._original = ref(original)
        self.lock = RLock()
        self.generation = original._mutation_generation
        self._last_change = None
        self._full_refresh = False
        self._dirty = {}
        self._host = {}
        self._path_orders = {}
        self._weights = {}
        self._orders = {}
        self._csr_weights = {}
        self._u = None
        self._v = None
        self._attrs = ()
        self._live_attrs = ()
        self._positions = None
        self.directed = original.is_directed()
        self.compact = getattr(original, "_compact_csr", False)
        self.native = bool(getattr(original, "cflag", False))
        self._bulk = _bulk_adjacency(original)
        if self.compact:
            self._patch_lock = getattr(original, "_cost_guard", self.lock)
            self._patch_generation = self.generation
            self._patches = bytearray() if storage is not None else None
        if not self.native:
            subscribe(
                original,
                self._observe,
                group_limit=None if self.compact else self._edit_limit,
            )
        self._set_nodes()

    @property
    def original(self):
        return self._original()

    def _set_nodes(self):
        self.profile = None
        if self.compact or self._bulk is not None:
            self.labels = self.original.nodes
            self.index = self.original._index if self.compact else self._bulk.index
            self.n = len(self.labels)
            return
        # Native deletion fills the hole with the last node. The iterator
        # follows the resulting dense CSR order without building attribute maps.
        self.labels = tuple(self.original if self.native else self.original.nodes)
        self.index = {node: i for i, node in enumerate(self.labels)}
        self.n = len(self.labels)

    def _edit_limit(self):
        # A larger update will reload its column, never individual edge IDs.
        return max(127, len(self._attrs) // 8)

    def _fold_change(self):
        if self._last_change is None:
            return
        _, data, keys = self._last_change
        if data is None or keys is None:
            self._full_refresh = True
            self._dirty.clear()
        elif not self._full_refresh:
            if type(data) is EdgeChanges:
                for key, ids in data.items():
                    if ids is None:
                        self._dirty[key] = None
                    else:
                        column = self._dirty.setdefault(key, set())
                        if column is not None:
                            column.update(ids)
                            if len(column) > self._edit_limit():
                                self._dirty[key] = None
                return
            for key in keys:
                if key is not None:
                    # A new comparison hook can affect any previously read key.
                    if type(key) is not str and type(key) is not int:
                        self._full_refresh = True
                        self._dirty.clear()
                        return
                    column = self._dirty.setdefault(key, set())
                    if column is not None:
                        column.add(id(data))
                        if len(column) > self._edit_limit():
                            self._dirty[key] = None

    def _observe(self, graph, generation, data, keys):
        if self.compact:
            # Stay under the writer's lock. Taking the execution lock here
            # would block a running request waiting for the weight column.
            with self._patch_lock:
                if self._patches is None:
                    return
                if (
                    generation != self._patch_generation + 1
                    or keys != {"weight"}
                    or not isinstance(data, np.ndarray)
                    or data.dtype != np.int32
                    or not data.flags.c_contiguous
                    or len(self._patches) + data.nbytes > _PATCH_BYTES
                ):
                    self._patches = None
                else:
                    # No per-batch references, even for many one-edge edits.
                    self._patches.extend(memoryview(data).cast("B"))
                self._patch_generation = generation
            return
        with self.lock:
            if self._last_change is None or generation != self._last_change[0]:
                expected = (
                    self.generation + 1
                    if self._last_change is None
                    else self._last_change[0] + 1
                )
                if generation != expected:
                    self._full_refresh = True
                self._fold_change()
            self._last_change = (generation, data, keys)

    def _edited_edges(self, changed):
        """Map attribute identities to unique edge IDs in this snapshot."""
        if self._positions is None:
            positions = getattr(_native(), "_GraphPositions", None)
            if positions is not None and len(self._attrs) <= 0x7FFFFFFF:
                self._positions = positions(self._attrs)
            else:
                self._positions = {id(d): i for i, d in enumerate(self._attrs)}
        if type(self._positions) is not dict:
            return self._positions.find(changed)
        if len(self._positions) != len(self._attrs):
            return None
        return [self._positions[x] for x in changed if x in self._positions]

    def _edited_arcs(self, order, edits):
        """Visit only the CSR rows with new weights. Never sort the full graph."""
        ptr, cols, ids = order
        if len(cols) > 0x7FFFFFFF:
            return None
        locate = getattr(_native(), "_graph_edited_arcs", None)
        if locate is not None and ids.dtype == np.int64:
            return locate(
                ptr,
                cols,
                ids,
                self._u,
                self._v,
                np.asarray(edits, dtype=np.int64),
                not self.directed,
            )
        result = []
        for edge in edits:
            u, v = self._u[edge], self._v[edge]
            arcs = ((u, v),) if self.directed or u == v else ((u, v), (v, u))
            for src, dst in arcs:
                lo, hi = ptr[src], ptr[src + 1]
                pos = lo + cols[lo:hi].searchsorted(dst)
                if pos >= hi or cols[pos] != dst or ids[pos] != edge:
                    return None
                result.append(pos)
        return np.asarray(result, dtype=np.int32)

    def _edit_weights(self, key, changed):
        # A shared factory mapping may back several edges. Rebuild only the
        # affected column when any identity is ambiguous or its type changed.
        if changed is None:
            # No sparse device patch is possible for this column. Resolve
            # it once, in bulk, only if another request needs these costs.
            del self._weights[key]
            return None
        edits = self._edited_edges(changed)
        if edits is None:
            del self._weights[key]
            return None
        if not edits:
            return None
        updated = None
        if len(edits) >= 32 and type(key) is str and _native() is not None:
            from easygraph.classes.graph import _CacheAwareEdgeAttrDict

            # Use the same scalar conversions and integer bounds as initial
            # construction. Keep these positions for the matching CSR arcs.
            updated = _native()._graph_weights(
                [self._attrs[i] for i in edits], key, self.n, _CacheAwareEdgeAttrDict
            )
        values = self._weights[key].copy()
        if updated is not None:
            edits = np.asarray(edits, dtype=np.int64)
            values[edits] = updated
        else:
            try:
                for i in edits:
                    values[i] = _double_weight(self._attrs[i].get(key, 1), self.n)
            except _UnsupportedWeight:
                del self._weights[key]
                return None
        self._weights[key] = values
        order = self._orders.get((False, False))
        if order is not None and len(edits) * 8 <= len(self._attrs):
            return self._edited_arcs(order, edits)
        return None

    def _refresh_columns(self, dirty, patches, *, byte_rank=False):
        if self.storage is not None:
            self.storage.invalidate_weights(
                self.key, dirty, patches, byte_rank=byte_rank
            )
        self._host = {k: v for k, v in self._host.items() if k[0] not in dirty}
        # Do not modify an array returned by an earlier request. For a sparse
        # edit a contiguous copy is cheaper than gathering every CSR weight.
        for k in tuple(self._csr_weights):
            key, layout = k
            if key not in dirty:
                continue
            before = self._csr_weights.pop(k)
            selected = patches.get(key)
            if layout == (False, False) and selected is not None:
                after = before.copy()
                after[selected] = self._weights[key][self._orders[layout][2][selected]]
                self._csr_weights[k] = after

    def refresh(self):
        current = self.original._mutation_generation
        if current == self.generation:
            return
        patches = {}
        byte_rank = False
        if self.compact:
            # A missed or oversized journal needs a new column only. Detach
            # the buffer before device invalidation so later edits cannot
            # modify positions already handed to a pending device reader.
            with self._patch_lock:
                current = self.original._mutation_generation
                if self._patches and self._patch_generation == current:
                    patches["weight"] = np.frombuffer(self._patches, dtype=np.int32)
                else:
                    # The topology is immutable. Reload all costs on the next read.
                    patches["weight"] = None
                self._patches = bytearray() if self.storage is not None else None
                self._patch_generation = current
                costs = self.original._weight
                byte_rank = costs is not None and costs.dtype == np.uint8
            self._dirty["weight"] = None
            self.profile = None
        else:
            self._fold_change()
        self.placement.records.clear()
        self._path_orders.clear()
        if self._attrs:
            # An exposed neighbor row may have been reordered since the snapshot.
            self._host.pop((None, "path.ties"), None)
            self._row_ordered = False
        if not self.compact and (
            self._full_refresh
            or self._last_change is None
            or self._last_change[0] != current
        ):
            if self.storage is not None:
                self.storage.discard(self.key)
            self._u = self._v = None
            self._attrs = ()
            self._live_attrs = ()
            self._positions = None
            self._orders.clear()
            self._weights.clear()
            self._csr_weights.clear()
            self._host.clear()
            self._set_nodes()
        elif self._dirty:
            for key, changed in self._dirty.items():
                if key in self._weights:
                    edited = self._edit_weights(key, changed)
                    if edited is not None:
                        patches[key] = edited
            self._refresh_columns(self._dirty, patches, byte_rank=byte_rank)
        self.generation = current
        self._dirty.clear()
        self._last_change = None
        self._full_refresh = False

    def _ordinary_adjacency(self):
        from easygraph.classes.directed_graph import DiGraph
        from easygraph.classes.graph import Graph

        graph = self.original
        if type(graph) not in (Graph, DiGraph):
            return None
        # The public edge list may already carry a materialized/lazy edge order.
        # Subclasses can also supply their own ordering and edge mappings.
        cache = getattr(graph, "cache", {})
        explicit_order = any(
            cache.get(k) is not None
            for k in ("edges", "_lazy_edges", "_lazy_edge_arrays")
        )
        if (
            not explicit_order
            and graph.adjlist_outer_dict_factory is dict
            and graph.adjlist_inner_dict_factory is dict
        ):
            return graph.adj

    def freeze_csr(self, weight):
        """One-shot outgoing rows. Mutable sessions still use csr() for edit IDs."""
        topology = None
        if weight is None and not self.native and self._bulk is None:
            build = getattr(_native(), "_graph_topology_csr", None)
            adj = self._ordinary_adjacency() if build is not None else None
            if type(adj) is dict:
                topology = build(adj, self.index, self.directed)
        if topology is None:
            row, col, data = self.csr(weight)
        else:
            row, col = topology
            data = None
        if self.original._mutation_generation != self.generation:
            raise RuntimeError("Graph changed during GPU preparation")
        return row, col, data if weight is not None else None

    def _snapshot_edges(self, weight=None):
        graph = self.original
        keys = self.index
        sources, targets, attributes = [], [], []
        adjacency = self._ordinary_adjacency()
        self._row_ordered = False
        if adjacency is not None:
            native = _native()
            if native is not None and type(adjacency) is dict:
                if type(weight) is str and hasattr(native, "_graph_weighted_snapshot"):
                    from easygraph.classes.graph import _CacheAwareEdgeAttrDict

                    saved = native._graph_weighted_snapshot(
                        adjacency, keys, self.directed, weight, _CacheAwareEdgeAttrDict
                    )
                else:
                    saved = native._graph_snapshot(adjacency, keys, self.directed)
                if saved is not None:
                    self._u, self._v, self._attrs = saved[:3]
                    self._row_ordered = self.directed
                    if len(saved) == 4:
                        self._weights[weight] = saved[3]
                    self._positions = None
                    return
            visited = set()
            for node, neighbors in adjacency.items():
                row = keys[node]
                for neighbor, data in neighbors.items():
                    if self.directed or neighbor not in visited:
                        sources.append(row)
                        targets.append(keys[neighbor])
                        attributes.append(data)
                if not self.directed:
                    visited.add(node)
        else:
            from easygraph.classes.directed_graph import DiGraph
            from easygraph.classes.graph import Graph

            # A custom edge view can reorder edges or return copies of the
            # attribute mappings. Re-read that view on the next mutation.
            provider = getattr(type(graph), "edges", None)
            if provider is not Graph.edges and provider is not DiGraph.edges:
                self._full_refresh = True
            for source, target, data in graph.edges:
                # Even inherited edges can receive copies from a row's items().
                if (
                    not self._full_refresh
                    and graph.get_edge_data(source, target) is not data
                ):
                    self._full_refresh = True
                sources.append(keys[source])
                targets.append(keys[target])
                attributes.append(data)
        self._u = np.asarray(sources, dtype=np.int64)
        self._v = np.asarray(targets, dtype=np.int64)
        self._attrs = attributes
        self._positions = None

    def edge_weights(self, weight=None):
        if self.compact:
            return self.original._values(weight)
        if self._bulk is not None:
            return self._bulk_csr(weight, ordered=False)[2]
        if self.native:
            return self.csr(weight)[2]
        return self.edges(weight)[2]

    def _native_arcs(self, weight):
        # Accept only the wrapper and its compiled base. Subclasses may
        # supply different public edges, and native keys are strings.
        if not self.native or (weight is not None and type(weight) is not str):
            return False
        from easygraph.classes._native_graphs import DiGraphC
        from easygraph.classes._native_graphs import GraphC

        cls = DiGraphC if self.directed else GraphC
        return type(self.original) in (cls, cls.__base__) and hasattr(cls, "_gpu_csr")

    def _native_sources(self, ptr):
        # A transpose alone doesn't need to retain the expanded sources.
        if self.directed and "native_endpoints" in self._orders:
            return self._orders["native_endpoints"][0]
        return np.repeat(np.arange(self.n, dtype=ptr.dtype), np.diff(ptr))

    def _check_live_weights(self, weight):
        """Re-read only dictionaries whose keys can run arbitrary comparisons."""
        column = self._weights[weight]
        updated = None
        for i in self._live_attrs:
            value = _double_weight(self._attrs[i].get(weight, 1), self.n)
            old = column[i]
            if value != old or (value == 0 and np.signbit(value) != np.signbit(old)):
                if updated is None:
                    updated = column.copy()
                updated[i] = value
        if updated is not None:
            self._path_orders.clear()
            self.placement.records.clear()
            self._refresh_columns({weight}, {})
            self._weights[weight] = updated

    def edges(self, weight=None, *, ordered=False):
        if self.compact:
            from ._csr_metrics import endpoints

            if "endpoints" not in self._orders:
                self._orders["endpoints"] = endpoints(self.original)
            u, v, indices = self._orders["endpoints"]
            if weight is None or self.original._weight is None:
                return u, v, np.broadcast_to(1.0, u.shape)
            return (
                u,
                v,
                np.asarray(self.original._values(weight)[indices], dtype=np.float64),
            )
        if not ordered and self._native_arcs(weight):
            ptr, cols, values = self.csr(weight)
            if "native_endpoints" not in self._orders:
                u = self._native_sources(ptr)
                v, keep = cols, None
                if not self.directed:
                    keep = u <= v
                    u, v = u[keep], v[keep]
                u.setflags(write=False)
                v.setflags(write=False)
                self._orders["native_endpoints"] = u, v, keep
            u, v, keep = self._orders["native_endpoints"]
            if keep is not None:
                key = (weight, "native_edge_values")
                if key not in self._host:
                    column = (
                        np.broadcast_to(1.0, u.shape)
                        if weight is None
                        else values[keep]
                    )
                    column.setflags(write=False)
                    self._host[key] = column
                values = self._host[key]
            return u, v, values
        if self._u is None:
            self._snapshot_edges(weight)
        if weight not in self._weights:
            if weight is None:
                column = np.broadcast_to(1.0, self._u.shape)
            else:
                from easygraph.classes.graph import _CacheAwareEdgeAttrDict
                from easygraph.classes.graph import _plain_attr_keys

                native = _native()
                column = (
                    None
                    if native is None
                    else native._graph_weights(
                        self._attrs, weight, self.n, _CacheAwareEdgeAttrDict
                    )
                )
                if column is None:
                    live = []

                    def values():
                        for i, data in enumerate(self._attrs):
                            if type(data) not in (
                                _CacheAwareEdgeAttrDict,
                                dict,
                            ) or not _plain_attr_keys(dict.__iter__(data)):
                                live.append(i)
                            yield _double_weight(data.get(weight, 1), self.n)

                    column = np.fromiter(values(), np.float64, count=len(self._u))
                    self._live_attrs = live
            self._weights[weight] = column
        elif self._live_attrs and weight is not None:
            self._check_live_weights(weight)
        return self._u, self._v, self._weights[weight]

    def cached_adjacency(self):
        """Return existing forward CSR indices without building another layout."""
        order = self._orders.get((False, False))
        return None if order is None else order[:2]

    def cached_path_order(self, start, distances, weight):
        """Reuse forward rows, reading only ambiguous neighbor orders from Python."""
        factory = getattr(_native(), "_GraphPathRows", None)
        csr = self.cached_adjacency()
        # At most ~4 MiB for row descriptors and selected int32 neighbor IDs.
        if factory is None or csr is None or 6 * self.n + len(csr[1]) > 1 << 20:
            return None
        adj = self._ordinary_adjacency()
        if type(adj) is not dict or self.original.edge_attr_dict_factory is not dict:
            return None
        # Directed snapshots already contain each full row in insertion order.
        # An undirected COO omits reverse arcs, including their tie order.
        ordered = self._row_ordered
        if ordered:
            csr = csr[0], self._v
        costs = None
        if weight is not None:
            if self._live_attrs and weight in self._weights:
                self._check_live_weights(weight)
            costs = (
                self._weights.get(weight)
                if ordered
                else self._csr_weights.get((weight, (False, False)))
            )
            if costs is None:
                return None
        key = (None, "path.ties")
        if key not in self._host:
            self._host[key] = factory()
        rows = self._host[key]
        return rows.order(adj, self.index, *csr, costs, start, distances, ordered)

    def _native_projection(self, weight, undirected):
        name = "native_weak" if undirected else "native_reverse"
        key = (weight, name)
        if key in self._host:
            return self._host[key]
        ptr, cols, values = self.csr(weight)
        if undirected:
            # The weighted merge below keeps each reciprocal arc's own cost.
            merge = getattr(_native(), "_graph_weak_csr", None)
            if weight is not None or merge is None or ptr.dtype != np.int32:
                return None
            ptr, cols = merge(ptr, cols)
        else:
            group = getattr(_native(), "_graph_coo_rows", None)
            if group is None:
                return None
            costs = None if weight is None else values
            incoming = group(
                cols, self._native_sources(ptr), self.n, True, False, costs
            )
            if incoming is None:
                return None
            ptr, cols, values = incoming
        # A generation has one topology, shared across all cost columns.
        ptr.setflags(write=False)
        cols.setflags(write=False)
        topology = self._host.setdefault(
            (None, name), (ptr, cols, np.broadcast_to(1.0, cols.shape))
        )
        if weight is not None:
            values.setflags(write=False)
            self._host[key] = (*topology[:2], values)
        return self._host[key]

    def _bulk_csr(self, weight, reverse=False, *, ordered=True):
        adj = self._bulk
        weighted = weight is not None and weight == adj.key and adj.costs is not None
        if reverse and self.directed:
            adj = adj.incoming(weighted)
        if ordered and not adj.ordered:
            cols, costs = self._orders.get("bulk", (None, None))
            if cols is None or (weighted and costs is None):
                from scipy.sparse import csr_matrix

                # Keep public tie order intact. Re-sort on the first weighted
                # request instead of retaining costs or a permutation for BFS.
                data = (
                    adj.costs.copy() if weighted else np.zeros(adj.col.size, np.uint8)
                )
                matrix = csr_matrix(
                    (data, adj.col.copy(), adj.row), shape=(self.n, self.n)
                )
                matrix.sort_indices()
                matrix.indices.flags.writeable = matrix.data.flags.writeable = False
                if cols is None:
                    cols = matrix.indices
                costs = matrix.data if weighted else None
                self._orders["bulk"] = cols, costs
        else:
            cols, costs = adj.col, adj.costs
        if not weighted:
            costs = np.broadcast_to(1.0, cols.shape)
        return adj.row, cols, costs

    def csr(self, weight=None, reverse=False, undirected=False):
        if self.compact:
            if undirected:
                raise UnsupportedInput("Compact inputs use explicit outgoing arcs")
            return self.original._csr(weight, reverse)
        if self._bulk is not None and not (self.directed and undirected):
            return self._bulk_csr(weight, reverse)
        if self.native and (not self.directed or not (reverse or undirected)):
            # The capsule owns an immutable generation. refresh() discards
            # all views on a native edit, including writes through attr proxies.
            key = (weight, "native_csr")
            if key not in self._host:
                ptr, cols, values = self.original._gpu_csr(weight)
                if self.original._mutation_generation != self.generation:
                    raise RuntimeError("Graph changed during GPU execution")
                if values is None:
                    values = np.broadcast_to(1.0, cols.shape)
                self._host[key] = ptr, cols, values
            return self._host[key]
        mirror = not self.directed or undirected
        layout = (bool(reverse and not mirror), bool(undirected and self.directed))
        if self._native_arcs(weight):
            result = self._native_projection(weight, undirected)
            if result is not None:
                return result
            # CSR arc IDs differ from the public order used by custom keys.
            layout = ("native", layout)
        u, v, w = self.edges(weight)
        if layout not in self._orders and _native() is not None:
            self._orders[layout] = _native()._graph_csr(
                self.n, u, v, mirror, reverse, self.directed and undirected
            )
        if layout not in self._orders:
            ids = np.arange(len(u))
            if mirror:
                different = u != v
                u, v, ids = (
                    np.r_[u, v[different]],
                    np.r_[v, u[different]],
                    np.r_[ids, ids[different]],
                )
            elif reverse:
                u, v = v, u
            order = np.lexsort((v, u))
            rows, cols, ids = u[order], v[order], ids[order]
            if self.directed and undirected and rows.size:
                unique = np.r_[True, (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])]
                rows, cols, ids = rows[unique], cols[unique], ids[unique]
            ptr = np.r_[
                0, np.cumsum(np.bincount(rows, minlength=self.n), dtype=np.int64)
            ]
            self._orders[layout] = ptr, cols, ids
        ptr, cols, ids = self._orders[layout]
        k = (weight, layout)
        if k not in self._csr_weights:
            self._csr_weights[k] = (
                np.broadcast_to(1.0, ids.shape) if weight is None else w[ids]
            )
        return ptr, cols, self._csr_weights[k]


class RequestGraph:
    """Qualify retained device views by the edge attribute read by this request."""

    __slots__ = (
        "_graph",
        "_weight",
        "_sampled_weight",
        "generation",
        "array_output",
        "device_output",
        "rates",
        "reuse_forward",
        "pack_columns",
        "preload_weights",
        "rank_prefetched_bytes",
        "requires_neighborhood",
        "bfs_queries",
        "window",
        "solver",
        "rank_precision",
        "rank_normalized",
        "rank_stats",
        "directed",
        "compact",
        "storage",
        "key",
    )

    def __init__(self, graph, weight):
        self._graph = graph
        self._weight = weight
        self._sampled_weight = None
        self.generation = getattr(graph, "generation", None)
        self.rates = None
        self.preload_weights = False
        self.rank_prefetched_bytes = None
        self.requires_neighborhood = False
        self.bfs_queries = 0
        self.window = None
        self.solver = None
        self.rank_precision = "auto"
        self.rank_normalized = False
        self.rank_stats = {}
        self.device_output = False
        self.array_output = self.reuse_forward = self.pack_columns = False
        self.directed = graph.directed
        self.compact = graph.compact
        self.storage = graph.storage
        self.key = graph.key

    @property
    def n(self):
        return self._graph.n

    @property
    def labels(self):
        return self._graph.labels

    @property
    def index(self):
        return self._graph.index

    @property
    def original(self):
        return self._graph.original

    def __getattr__(self, name):
        return getattr(self._graph, name)

    def edges(self, weight=None, **kwargs):
        # Once the edge list has supplied this request's weights, the
        # ranking and device caches must use that same observation.
        rows = self._graph.edges(weight, **kwargs)
        self._sampled_weight = weight
        return rows

    def _dependency(self, dependency):
        # A retained result (e.g. paths.valid) can bypass edges() altogether.
        weight = self._weight if dependency is ... else dependency
        graph = self._graph
        if (
            weight is not None
            and weight is not self._sampled_weight
            and getattr(graph, "_live_attrs", ())
            and weight in graph._weights
        ):
            graph._check_live_weights(weight)
        return weight

    def device_cache(
        self, device, key, builder, *, dependency=..., patch=None, retain=True
    ):
        import cupy as cp

        weight = self._dependency(dependency)
        with cp.cuda.Device(device):
            return self._graph.storage.get(
                self._graph.key, weight, int(device), key, builder, patch, retain
            )

    def record_hops(self, distance):
        """Propagate a proven lower bound from a traversal to placement."""
        from dataclasses import replace

        original = self.original
        state = self._graph
        if original._mutation_generation != state.generation:
            return
        if state.profile is not None and state.profile.diameter_lower_bound >= distance:
            return
        if self.compact:
            original._observed_hops = max(
                getattr(original, "_observed_hops", 0), distance
            )
            profile = original._profile
            if profile is not None and profile.diameter_lower_bound < distance:
                original._profile = replace(profile, diameter_lower_bound=distance)
        elif not state.native:
            cache = original.cache
            cache["__eggpu_observed_hops"] = max(
                cache.get("__eggpu_observed_hops", 0), distance
            )
        if state.profile is not None and state.profile.diameter_lower_bound < distance:
            state.profile = replace(state.profile, diameter_lower_bound=distance)
        state.placement.records.clear()

    def topology_hint(self, key):
        """Return a host-side fact only if it was proven for this topology."""
        return self._graph._host.get((None, key))

    def host_cache(self, key, builder, *, dependency=...):
        ident = (self._dependency(dependency), key)
        if ident not in self._graph._host:
            self._graph._host[ident] = builder()
        return self._graph._host[ident]
