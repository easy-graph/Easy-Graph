"""Shared topology and weight views for synchronous graph requests."""

from collections import OrderedDict
from threading import RLock
from weakref import ref

import numpy as np

from easygraph.classes._state_tracking import subscribe
from ._placement import PlacementHistory
from ._cooperative_cuda import UnsupportedInput


def _double_weight(value, order):
    if type(value) is float or isinstance(value, (np.float32, np.float64)):
        return value
    if isinstance(value, (int, np.integer)) and abs(int(value)) <= 2**53 // max(
        1, order
    ):
        return float(value)
    raise UnsupportedInput("Edge weights require arithmetic outside the GPU FP64 range")


class DeviceViews:
    """Budget retained CuPy allocations, including aliased slices, across graphs."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.entries = OrderedDict()
        self.references = {}
        self.bytes = 0
        self.lock = RLock()

    def _allocations(self, value, device):
        if isinstance(value, (list, tuple, dict)):
            parts = value.values() if isinstance(value, dict) else value
            result = {}
            for part in parts:
                allocs = self._allocations(part, device)
                if allocs is None:
                    return None
                result.update(allocs)
            return result
        if isinstance(value, (str, int, float, bool, type(None), np.generic)):
            return {}
        mem = getattr(getattr(value, "data", None), "mem", None)
        if mem is None:
            return None
        return {(device, mem.ptr): mem.size}

    def get(self, graph_key, weight, device, key, build):
        ident = (graph_key, weight, device, key)
        with self.lock:
            if ident in self.entries:
                self.entries.move_to_end(ident)
                return self.entries[ident][0]
        value = build()
        allocations = self._allocations(value, device)
        if not allocations or sum(allocations.values()) > self.capacity:
            return value
        with self.lock:
            if ident in self.entries:
                return self.entries[ident][0]
            self.entries[ident] = (value, allocations)
            for addr, size in allocations.items():
                count = self.references.get(addr, 0)
                if count == 0:
                    self.bytes += size
                self.references[addr] = count + 1
            while self.bytes > self.capacity:
                self._drop(next(iter(self.entries)))
        return value

    def _drop(self, ident):
        _, allocations = self.entries.pop(ident)
        for addr, size in allocations.items():
            self.references[addr] -= 1
            if self.references[addr] == 0:
                del self.references[addr]
                self.bytes -= size

    def discard(self, graph_key, weights=None):
        with self.lock:
            for ident in list(self.entries):
                if ident[0] is graph_key and (weights is None or ident[1] in weights):
                    self._drop(ident)


class PreparedGraph:
    def __init__(self, original, storage):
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
        self._weights = {}
        self._orders = {}
        self._csr_weights = {}
        self._u = None
        self._v = None
        self.directed = original.is_directed()
        subscribe(original, self._observe)
        self._set_nodes()

    @property
    def original(self):
        return self._original()

    def _set_nodes(self):
        self.labels = tuple(self.original.nodes)
        self.index = {node: i for i, node in enumerate(self.labels)}
        self.n = len(self.labels)

    def _fold_change(self):
        if self._last_change is None:
            return
        _, data, keys = self._last_change
        if data is None or keys is None:
            self._full_refresh = True
            self._dirty.clear()
        elif not self._full_refresh:
            for key in keys:
                if key is not None:
                    self._dirty.setdefault(key, set()).add(id(data))

    def _observe(self, graph, generation, data, keys):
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

    def refresh(self):
        current = self.original._mutation_generation
        if current == self.generation:
            return
        self._fold_change()
        self.placement.records.clear()
        if (
            self._full_refresh
            or self._last_change is None
            or self._last_change[0] != current
        ):
            self.storage.discard(self.key)
            self._u = self._v = None
            self._attrs = ()
            self._positions = None
            self._orders.clear()
            self._weights.clear()
            self._csr_weights.clear()
            self._host.clear()
            self._set_nodes()
        elif self._dirty:
            self.storage.discard(self.key, self._dirty)
            for key, changed in self._dirty.items():
                if key in self._weights:
                    # A custom factory can share one mapping between multiple edges.
                    # Rebuild only the affected column when positions are ambiguous.
                    if len(self._positions) != len(self._attrs):
                        del self._weights[key]
                        continue
                    for identity in changed:
                        i = self._positions.get(identity)
                        if i is not None:
                            try:
                                self._weights[key][i] = _double_weight(
                                    self._attrs[i].get(key, 1), self.n
                                )
                            except UnsupportedInput:
                                del self._weights[key]
                                break
            self._csr_weights = {
                k: v for k, v in self._csr_weights.items() if k[0] not in self._dirty
            }
            self._host = {
                k: v for k, v in self._host.items() if k[0] not in self._dirty
            }
        self.generation = current
        self._dirty.clear()
        self._last_change = None
        self._full_refresh = False

    def _snapshot_edges(self):
        from easygraph.classes.graph import Graph
        from easygraph.classes.directed_graph import DiGraph

        graph = self.original
        keys = self.index
        sources, targets, attributes = [], [], []
        # The public edge list may already carry a materialized/lazy edge order.
        # Subclasses can also supply their own ordering and edge mappings.
        cache = getattr(graph, "cache", {})
        explicit_order = any(
            cache.get(k) is not None
            for k in ("edges", "_lazy_edges", "_lazy_edge_arrays")
        )
        if type(graph) in (Graph, DiGraph) and not explicit_order:
            visited = set()
            for node, neighbors in graph.adj.items():
                row = keys[node]
                for neighbor, data in neighbors.items():
                    if self.directed or neighbor not in visited:
                        sources.append(row)
                        targets.append(keys[neighbor])
                        attributes.append(data)
                if not self.directed:
                    visited.add(node)
        else:
            for source, target, data in graph.edges:
                sources.append(keys[source])
                targets.append(keys[target])
                attributes.append(data)
        self._u = np.asarray(sources, dtype=np.int64)
        self._v = np.asarray(targets, dtype=np.int64)
        self._attrs = attributes
        self._positions = None

    def edges(self, weight=None):
        if self._u is None:
            self._snapshot_edges()
        if weight not in self._weights:
            if weight is not None and self._positions is None:
                self._positions = {id(data): i for i, data in enumerate(self._attrs)}
            self._weights[weight] = (
                np.broadcast_to(1.0, self._u.shape)
                if weight is None
                else np.fromiter(
                    (_double_weight(d.get(weight, 1), self.n) for d in self._attrs),
                    np.float64,
                    count=len(self._u),
                )
            )
        return self._u, self._v, self._weights[weight]

    def cached_adjacency(self):
        """Return existing forward CSR indices without building another layout."""
        order = self._orders.get((False, False))
        return None if order is None else order[:2]

    def csr(self, weight=None, reverse=False, undirected=False):
        u, v, w = self.edges(weight)
        mirror = not self.directed or undirected
        layout = (bool(reverse and not mirror), bool(undirected and self.directed))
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

    def __init__(self, graph, weight):
        self._graph = graph
        self._weight = weight

    def __getattr__(self, name):
        return getattr(self._graph, name)

    def device_cache(self, device, key, builder, *, dependency=...):
        import cupy as cp

        weight = self._weight if dependency is ... else dependency
        with cp.cuda.Device(device):
            return self._graph.storage.get(
                self._graph.key, weight, int(device), key, builder
            )

    def host_cache(self, key, builder, *, dependency=...):
        weight = self._weight if dependency is ... else dependency
        ident = (weight, key)
        if ident not in self._graph._host:
            self._graph._host[ident] = builder()
        return self._graph._host[ident]
