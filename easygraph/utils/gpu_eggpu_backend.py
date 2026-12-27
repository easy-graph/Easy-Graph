import copy
import math
import operator
import os
import sys
import time
import warnings
import weakref

from collections.abc import Mapping

from easygraph._gpu_context import cuda_devices_hidden
from easygraph.functions._node_checks import check_sources as _check_sources
from easygraph.gpu._path_output import _ordered_path_mapping
from easygraph.utils import gpu_adaptive_policy as adaptive_policy
from easygraph.utils.gpu_runtime import call_without_gpu as _temporarily_disable_gpu_env
from easygraph.utils.gpu_runtime import gpu_runtime_enabled
from easygraph.utils.gpu_runtime import gpu_strict_errors


_LAST_KERNEL_SECONDS = {}
_PREPARED_CACHE_KEY = "__eggpu_prepared_graph__"
_HASH_MASK = (1 << 64) - 1
# d_bfs_int_to_double uses signed int for both total and the final grid stride.
_BFS_MAX_CELLS = (1 << 31) - 65535 * 256
_RESULT_CACHE_ENABLED = False
_RESULT_CACHE_RETURN_COPY = True
_RESULT_CACHE_MAX_ITEMS = 8
_RESULT_CACHE_MAX_NODES = 2000000
_FALLBACK_GRAPH_CACHE = weakref.WeakKeyDictionary()
_CPP_GRAPH_CACHE_KEY = "__eggpu_cpp_graph__"
_CPP_GRAPH_CACHE_CTX_KEY = "__eggpu_cpp_graph_ctx__"
_CPP_DIRECT_DISABLED = os.environ.get(
    "EASYGRAPH_GPU_DISABLE_CPP_DIRECT", ""
).strip().upper() in {
    "1",
    "TRUE",
    "ON",
    "YES",
}
_GRAPH_CONTEXT_CACHE_DISABLED = os.environ.get(
    "EASYGRAPH_GPU_DISABLE_GRAPH_CONTEXT_CACHE", ""
).strip().upper() in {
    "1",
    "TRUE",
    "ON",
    "YES",
}
_CPP_GRAPH_CACHE_DISABLED = os.environ.get(
    "EASYGRAPH_GPU_DISABLE_CPP_GRAPH_CACHE", ""
).strip().upper() in {
    "1",
    "TRUE",
    "ON",
    "YES",
}
_GRAPH_CTX_VALIDATE_EVERY = max(
    1,
    int(os.environ.get("EASYGRAPH_GPU_CTX_VALIDATE_EVERY", "32")),
)


def _env_bool(name, default):
    value = os.environ.get(name)
    if value is None:
        return bool(default)
    return value.strip().upper() in {"1", "TRUE", "ON", "YES"}


_CPP_PREFER_DICT_DEFAULT = _env_bool("EASYGRAPH_GPU_PREFER_CPP_DICT", False)
_CPP_PREFER_DICT_GLOBAL_SET = (
    os.environ.get("EASYGRAPH_GPU_PREFER_CPP_DICT") is not None
)
_CPP_PR_PREFER_DICT = _env_bool(
    "EASYGRAPH_GPU_PR_PREFER_CPP_DICT",
    _CPP_PREFER_DICT_DEFAULT if _CPP_PREFER_DICT_GLOBAL_SET else False,
)
_CPP_LCC_PREFER_DICT = _env_bool(
    "EASYGRAPH_GPU_LCC_PREFER_CPP_DICT",
    _CPP_PREFER_DICT_DEFAULT if _CPP_PREFER_DICT_GLOBAL_SET else False,
)
_CPP_CC_PREFER_DICT = _env_bool(
    "EASYGRAPH_GPU_CC_PREFER_CPP_DICT",
    _CPP_PREFER_DICT_DEFAULT if _CPP_PREFER_DICT_GLOBAL_SET else False,
)


def _native_cuda_available():
    # CPU wheels export several cpp_gpu_* stubs. Only check CUDA-only
    # bindings, without probing a device or requiring the session runtime.
    try:
        import cpp_easygraph
    except ImportError:
        return False
    return any(
        callable(getattr(cpp_easygraph, name, None))
        for name in (
            "cpp_gpu_device_csr_cache_stats",
            "cpp_gpu_constraint_dense",
            "cpp_gpu_effective_size_dense",
            "cpp_gpu_hierarchy_dense",
            "cpp_egmgpu_single_execute",
        )
    )


def eggpu_backend_enabled():
    if not gpu_runtime_enabled() or cuda_devices_hidden():
        return False
    # In strict mode let the operation report a missing native backend.
    return gpu_strict_errors() or _native_cuda_available()


def _require_native_cuda():
    if gpu_runtime_enabled() and not _native_cuda_available():
        raise RuntimeError("EasyGraph requires a CUDA-enabled native extension")


def set_last_kernel_time(key, seconds):
    if seconds is None:
        _LAST_KERNEL_SECONDS.pop(key, None)
    else:
        _LAST_KERNEL_SECONDS[key] = float(seconds)


def get_last_kernel_time(key):
    return _LAST_KERNEL_SECONDS.get(key)


def _edge_slots(prepared):
    return adaptive_policy.edge_slots(prepared)


def _is_bulk_graph(G):
    return bool(getattr(G, "_eggpu_bulk_csr", False))


def _bulk_weight_available(G, weight):
    return (
        _is_bulk_graph(G)
        and weight is not None
        and getattr(G, "weight_key", None) == str(weight)
    )


def _compact_node_sequence(nodes):
    return nodes if isinstance(nodes, (range, tuple)) else tuple(nodes)


def _range_index(key, size):
    if type(key) is not int:
        try:
            hash(key)
            key = operator.index(key)
        except TypeError:
            return None
    return key if 0 <= key < size else None


class _ContiguousNodeDict(dict):
    """Sparse-attribute node mapping for implicit labels ``0..N-1``.

    Bulk CSR inputs deliberately avoid millions of Python node objects.  MST
    results nevertheless need to preserve the EasyGraph Graph contract, so
    this mapping exposes every integer node while allocating an attribute
    dictionary only when a caller actually accesses or modifies that node.
    """

    _implicit_range = True

    def __init__(self, size):
        self._size = int(size)
        self._attrs = {}

    def __len__(self):
        return self._size

    def __iter__(self):
        return iter(range(self._size))

    def __contains__(self, key):
        return _range_index(key, self._size) is not None

    def __getitem__(self, key):
        idx = _range_index(key, self._size)
        if idx is None:
            raise KeyError(key)
        return self._attrs.setdefault(idx, {})

    def __setitem__(self, key, value):
        idx = _range_index(key, self._size)
        if idx is None:
            raise KeyError(key)
        self._attrs[idx] = value

    def get(self, key, default=None):
        idx = _range_index(key, self._size)
        if idx is None:
            return default
        return self._attrs.get(idx, {})

    def keys(self):
        return range(self._size)

    def values(self):
        for node in range(self._size):
            yield self._attrs.get(node, {})

    def items(self):
        for node in range(self._size):
            yield node, self._attrs.get(node, {})

    def copy(self):
        return {node: dict(attrs) for node, attrs in self.items()}


class _IdentityIndexDict(dict):
    """Dict-compatible identity mapping without materializing N entries."""

    def __init__(self, size):
        self._size = int(size)

    def __len__(self):
        return self._size

    def __iter__(self):
        return iter(range(self._size))

    def __contains__(self, key):
        return _range_index(key, self._size) is not None

    def __getitem__(self, key):
        idx = _range_index(key, self._size)
        if idx is None:
            raise KeyError(key)
        return idx

    def get(self, key, default=None):
        idx = _range_index(key, self._size)
        return default if idx is None else idx

    def keys(self):
        return range(self._size)

    def values(self):
        return range(self._size)

    def items(self):
        return ((node, node) for node in range(self._size))


def _restore_bulk_mst_tree_contract(tree, prepared):
    """Attach the implicit bulk-CSR node domain to a native MST result."""

    if tree is None or not prepared.get("bulk_csr"):
        return tree
    nodes = prepared.get("nodes", ())
    node_count = len(nodes)
    if len(tree) == node_count:
        return tree

    node_map = _ContiguousNodeDict(node_count)
    identity = _IdentityIndexDict(node_count)
    tree._node = node_map
    tree._node_index = identity
    tree._id = node_count
    cache = tree.cache if isinstance(getattr(tree, "cache", None), dict) else {}
    cache["index2node"] = identity
    cache["node_index"] = identity
    cache["_compact_zero_based_node_count"] = node_count
    lazy_arrays = cache.get("_lazy_edge_arrays")
    if lazy_arrays is not None and len(lazy_arrays) >= 1:
        cache["_lazy_edge_count"] = len(lazy_arrays[0])
    tree.cache = cache
    return tree


class _DenseResultShapeError(ValueError):
    """Raised when a native dense result violates its documented ABI shape."""


class _DenseValueDict(Mapping):
    """Read-only mapping over a dense result vector.

    EGGPU's bulk-result contract is a node-to-value ``Mapping``.  Keeping this
    object out of the ``dict`` inheritance hierarchy is deliberate: an empty
    base ``dict`` with overridden accessors is not a conforming dictionary
    (for example, equality and the C JSON encoder inspect its empty storage).
    This mapping keeps dense storage, supports normal mapping equality and
    ``dict(result)``, and rejects mutation explicitly.
    """

    def __init__(self, nodes, values, node_to_idx=None, dtype=float):
        self._nodes = _compact_node_sequence(nodes)
        self._values = _normalize_dense_array(
            values,
            len(self._nodes),
            dtype=dtype,
            result_name="dense node-value mapping",
        )
        self._values.setflags(write=False)
        self._node_to_idx = node_to_idx if isinstance(node_to_idx, dict) else None
        self._contiguous_zero_based = (
            isinstance(self._nodes, range)
            and self._nodes.start == 0
            and self._nodes.step == 1
        )
        self._value_cast = int if self._values.dtype.kind in {"i", "u"} else float
        self._index = None

    def _idx(self, key):
        if self._node_to_idx is not None:
            return self._node_to_idx.get(key)
        if self._contiguous_zero_based:
            return _range_index(key, len(self._nodes))
        if self._index is None:
            self._index = {node: i for i, node in enumerate(self._nodes)}
        return self._index.get(key)

    def __len__(self):
        return len(self._nodes)

    def __iter__(self):
        return iter(self._nodes)

    def __contains__(self, key):
        return self._idx(key) is not None

    def __getitem__(self, key):
        idx = self._idx(key)
        if idx is None:
            raise KeyError(key)
        return self._value_cast(self._values[int(idx)])

    def get(self, key, default=None):
        idx = self._idx(key)
        if idx is None:
            return default
        return self._value_cast(self._values[int(idx)])

    def keys(self):
        return self._nodes if self._contiguous_zero_based else list(self._nodes)

    def values(self):
        return self._values

    def items(self):
        for i, node in enumerate(self._nodes):
            yield node, self._value_cast(self._values[i])

    def copy(self):
        return dict(self.items())

    def to_dict(self):
        return dict(self.items())

    def to_numpy(self, copy=False):
        return self._values.copy() if copy else self._values

    def tolist(self):
        return self._values.tolist()

    def __array__(self, dtype=None):
        import numpy as np

        return np.asarray(self._values, dtype=dtype)

    def __repr__(self):
        if len(self._nodes) > 1000:
            return (
                f"{self.__class__.__name__}(nodes={len(self._nodes)}, "
                f"dtype={self._values.dtype}, materialized=False)"
            )
        return repr(self.to_dict())


class _DenseDistanceDict(Mapping):
    def __init__(self, nodes, values, node_to_idx=None):
        self._nodes = _compact_node_sequence(nodes)
        self._values = _normalize_dense_array(
            values,
            len(self._nodes),
            dtype="float64",
            result_name="dense distance mapping",
        )
        self._values.setflags(write=False)
        self._node_to_idx = node_to_idx if isinstance(node_to_idx, dict) else None
        self._contiguous_zero_based = (
            isinstance(self._nodes, range)
            and self._nodes.start == 0
            and self._nodes.step == 1
        )
        self._index = None
        self._finite_idxs = None
        self._source = None
        self._snapshot = None

    def _idx(self, key):
        if self._node_to_idx is not None:
            return self._node_to_idx.get(key)
        if self._contiguous_zero_based:
            return _range_index(key, len(self._nodes))
        if self._index is None:
            self._index = {node: i for i, node in enumerate(self._nodes)}
        return self._index.get(key)

    def _finite_indices(self):
        if self._snapshot is not None:
            self._order(self._source, *self._snapshot)
            self._snapshot = None
        elif self._finite_idxs is None:
            import numpy as np

            self._finite_idxs = np.flatnonzero(np.isfinite(self._values))
        return self._finite_idxs

    def _order(self, source, adj, weight):
        """Keep matrix columns intact. Only ties require graph order."""
        import numpy as np

        self._source = source
        finite = np.flatnonzero(np.isfinite(self._values))
        distances = self._values[finite]
        native = getattr(adj, "cflag", False)
        if weight is None and (not native or adj.is_directed()):
            # GPU hop counts give each layer's exact output span. Only read
            # predecessor rows for tied layers, in their established order.
            from itertools import chain

            if not len(finite) or distances.max() >= len(finite):
                raise RuntimeError("Invalid native hop distances")
            hops = distances.astype(np.intp)
            counts = np.bincount(hops)
            if counts[0] != 1 or not counts.all():
                raise RuntimeError("Invalid native hop layers")
            starts = counts.cumsum() - counts
            indices = np.empty(len(finite), dtype=np.int32)
            indices[starts[hops]] = finite
            neighbors = adj.neighbors if native else adj.__getitem__
            lookup = (
                self._idx
                if self._node_to_idx is None
                else self._node_to_idx.__getitem__
            )

            def select(labels, depth):
                candidates = np.fromiter(map(lookup, labels), np.intp, len(labels))
                return candidates[self._values[candidates] == depth]

            for depth in np.flatnonzero(counts > 1):
                begin = starts[depth]
                parents = indices[starts[depth - 1] : begin]
                rows = (neighbors(self._nodes[i]) for i in parents)
                first = tuple(next(rows)) if native else next(rows)
                # A hub can already supply the entire layer, even when its
                # siblings all point to the same thousands of children.
                layer = select(first, depth) if len(first) >= counts[depth] else ()
                if len(layer) != counts[depth]:
                    labels = dict.fromkeys(chain(first, chain.from_iterable(rows)))
                    layer = select(labels, depth)
                if len(layer) != counts[depth]:
                    raise RuntimeError("Native distances disagree with the graph")
                indices[begin : begin + len(layer)] = layer
            self._finite_idxs = indices
            return

        order = distances.argsort()
        if np.any(distances[order[1:]] == distances[order[:-1]]):
            labels = _path_prefix(adj, source, None, self, weight)
            if len(labels) != len(finite):
                raise RuntimeError("Native distances disagree with the graph")
            self._finite_idxs = np.fromiter(
                map(self._idx, labels), np.int32, len(labels)
            )
        else:
            self._finite_idxs = finite[order].astype(np.int32)

    def __len__(self):
        if self._snapshot is not None:
            import numpy as np

            return int(np.count_nonzero(np.isfinite(self._values)))
        return int(len(self._finite_indices()))

    def __iter__(self):
        indices = self._finite_indices()
        if self._source is not None and len(indices):
            yield self._source
            indices = indices[1:]
        for idx in indices:
            yield self._nodes[int(idx)]

    def __contains__(self, key):
        idx = self._idx(key)
        if idx is None:
            return False
        val = float(self._values[int(idx)])
        return math.isfinite(val)

    def __getitem__(self, key):
        idx = self._idx(key)
        if idx is None:
            raise KeyError(key)
        val = float(self._values[int(idx)])
        if not math.isfinite(val):
            raise KeyError(key)
        return val

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def values(self):
        return self._values[self._finite_indices()]

    def items(self):
        for node, idx in zip(self, self._finite_indices()):
            yield node, float(self._values[idx])

    def keys(self):
        return list(iter(self))

    def copy(self):
        return dict(self.items())

    def to_numpy(self, copy=False):
        return self._values.copy() if copy else self._values

    def __repr__(self):
        if len(self._nodes) > 1000:
            return (
                f"{self.__class__.__name__}(nodes={len(self._nodes)}, "
                f"reachable={len(self)}, materialized=False)"
            )
        return repr(self.copy())


class _DenseMultiSourceSSSPDict(Mapping):
    def __init__(
        self,
        sources,
        nodes,
        values,
        node_to_idx=None,
        *,
        allow_leading_sentinel=False,
        result_name="multi-source SSSP values_dense",
    ):
        self._sources = list(sources)
        self._nodes = _compact_node_sequence(nodes)
        self._values = _normalize_dense_matrix(
            values,
            len(self._sources),
            len(self._nodes),
            dtype="float64",
            allow_leading_sentinel=allow_leading_sentinel,
            result_name=result_name,
        )
        self._values.setflags(write=False)
        self._node_to_idx = node_to_idx if isinstance(node_to_idx, dict) else None
        self._source_to_row = {source: row for row, source in enumerate(self._sources)}
        self._rows = {}
        self._snapshot = None

    def __len__(self):
        return len(self._sources)

    def __iter__(self):
        return iter(self._sources)

    def __contains__(self, key):
        return key in self._source_to_row

    def __getitem__(self, key):
        row = self._source_to_row.get(key)
        if row is None:
            raise KeyError(key) from None
        cached = self._rows.get(row)
        if cached is None:
            cached = _DenseDistanceDict(
                self._nodes,
                self._values[row],
                node_to_idx=self._node_to_idx,
            )
            if self._snapshot is not None:
                cached._source = self._sources[row]
                cached._snapshot = self._snapshot
            self._rows[row] = cached
        return cached

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def values(self):
        return [self[source] for source in self._sources]

    def items(self):
        for source in self._sources:
            yield source, self[source]

    def keys(self):
        return list(self._sources)

    def copy(self):
        return {source: self[source].copy() for source in self._sources}

    def to_numpy(self, copy=False):
        return self._values.copy() if copy else self._values

    def __repr__(self):
        if len(self._nodes) > 1000:
            return (
                f"{self.__class__.__name__}(sources={len(self._sources)}, "
                f"nodes={len(self._nodes)}, materialized=False)"
            )
        return repr(self.copy())


class _DenseComponentCollection:
    """Deferred EasyGraph component-set view over compact integer labels."""

    def __init__(self, nodes, labels):
        import numpy as np

        self._nodes = _compact_node_sequence(nodes)
        self._labels = np.asarray(labels, dtype=np.int32).reshape(-1)
        if len(self._labels) != len(self._nodes):
            raise ValueError("component label count does not match node count")

    def labels_numpy(self, copy=False):
        return self._labels.copy() if copy else self._labels

    def __iter__(self):
        import numpy as np

        if not len(self._labels):
            return
        order = np.argsort(self._labels, kind="stable")
        ordered_labels = self._labels[order]
        boundaries = np.flatnonzero(ordered_labels[1:] != ordered_labels[:-1]) + 1
        start = 0
        contiguous = isinstance(self._nodes, range)
        for end in np.append(boundaries, len(order)):
            idxs = order[start : int(end)]
            if contiguous:
                yield {int(idx) for idx in idxs}
            else:
                yield {self._nodes[int(idx)] for idx in idxs}
            start = int(end)

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(nodes={len(self._nodes)}, "
            "component_sets_materialized=False)"
        )


def _graph_cache_dict(G):
    cache = getattr(G, "cache", None)
    if isinstance(cache, dict):
        return cache
    try:
        cache = _FALLBACK_GRAPH_CACHE.get(G)
        if cache is None:
            cache = {}
            _FALLBACK_GRAPH_CACHE[G] = cache
        return cache
    except TypeError:
        # Some extension types are not weak-referenceable.
        return None


def _cpp_graph_cache_keys(directed_mode, host_mode=False):
    suffix = "directed" if bool(directed_mode) else "undirected"
    if host_mode:
        suffix = f"host:{suffix}"
    return f"{_CPP_GRAPH_CACHE_KEY}:{suffix}", f"{_CPP_GRAPH_CACHE_CTX_KEY}:{suffix}"


def _build_cpp_graph(G, directed_mode):
    if _is_bulk_graph(G):
        return G.cpp()
    cpp_graph = None
    try:
        import cpp_easygraph

        fast_builder = getattr(cpp_easygraph, "cpp_graph_from_easygraph", None)
        if fast_builder is not None:
            source = G
            if getattr(getattr(G, "_node", None), "_implicit_range", False):
                # Older converters read the empty base dict of implicit nodes.
                # Lazy MST rows already include isolates in node order. Share
                # their keys and edges, supplying only sparse node attributes.
                from easygraph.classes.graph import Graph

                source = Graph()
                source.graph = G.graph
                source._adj = G.adj
                source._node = dict.fromkeys(source._adj, {})
                source._node.update(G._node._attrs)
            cpp_graph = fast_builder(source, directed_mode)
    except Exception:
        cpp_graph = None
    if cpp_graph is None:
        cpp_graph = G.cpp()
    return cpp_graph


def _get_cached_cpp_graph(G, prepared=None, directed_override=None, host_mode=False):
    if _CPP_DIRECT_DISABLED:
        return None
    if prepared is not None and prepared.get("native_path"):
        return G
    if not hasattr(G, "cpp"):
        return None
    if prepared is None or not isinstance(prepared, dict):
        prepared = _prepare_graph_cache(G)
    ctx_id = prepared.get("ctx_id")
    directed_mode = (
        bool(prepared.get("directed", G.is_directed()))
        if directed_override is None
        else bool(directed_override)
    )
    cache = None if _CPP_GRAPH_CACHE_DISABLED else _graph_cache_dict(G)
    cache_key, cache_ctx_key = _cpp_graph_cache_keys(
        directed_mode,
        host_mode=bool(host_mode),
    )
    if cache is not None:
        cached = cache.get(cache_key)
        cached_ctx = cache.get(cache_ctx_key)
        if cached is not None and cached_ctx == ctx_id:
            return cached
    if host_mode:
        cpp_graph = _temporarily_disable_gpu_env(
            lambda: _build_cpp_graph(G, directed_mode)
        )
    else:
        cpp_graph = _build_cpp_graph(G, directed_mode)
    if cache is not None:
        cache[cache_key] = cpp_graph
        cache[cache_ctx_key] = ctx_id
    return cpp_graph


def _cpp_gpu_pagerank(prepared, G, alpha, max_iter, eps, weight):
    cpp_graph = _get_cached_cpp_graph(G, prepared=prepared)
    if cpp_graph is None:
        return None
    import cpp_easygraph

    nodes = prepared.get("nodes", [])
    target_len = len(nodes)
    dict_attempted = False
    if _CPP_PR_PREFER_DICT and hasattr(cpp_easygraph, "cpp_gpu_pagerank"):
        dict_attempted = True
        out = cpp_easygraph.cpp_gpu_pagerank(
            cpp_graph,
            alpha=float(alpha),
            max_iterator=int(max_iter),
            threshold=float(eps),
            weight=weight,
        )
        if isinstance(out, dict):
            values = out.get("values")
            kernel_s = out.get("kernel_seconds")
            if isinstance(values, dict):
                if (
                    target_len > 0
                    and len(values) == 0
                    and (kernel_s is None or float(kernel_s) == 0.0)
                ):
                    return None
                return values, (float(kernel_s) if kernel_s is not None else None)

    if hasattr(cpp_easygraph, "cpp_gpu_pagerank_dense"):
        out = cpp_easygraph.cpp_gpu_pagerank_dense(
            cpp_graph,
            alpha=float(alpha),
            max_iterator=int(max_iter),
            threshold=float(eps),
            weight=weight,
        )
        if isinstance(out, dict):
            dense = out.get("values_dense")
            if dense is not None:
                kernel_s = out.get("kernel_seconds")
                vals = _normalize_dense_array(
                    dense,
                    target_len,
                    dtype="float64",
                    allow_leading_sentinel=True,
                    result_name="PageRank values_dense",
                )
                values = _DenseValueDict(
                    nodes,
                    vals,
                    node_to_idx=prepared.get("node_to_idx"),
                    dtype=float,
                )
                return values, (float(kernel_s) if kernel_s is not None else None)

    if dict_attempted or not hasattr(cpp_easygraph, "cpp_gpu_pagerank"):
        return None
    out = cpp_easygraph.cpp_gpu_pagerank(
        cpp_graph,
        alpha=float(alpha),
        max_iterator=int(max_iter),
        threshold=float(eps),
        weight=weight,
    )
    if not isinstance(out, dict):
        return None
    values = out.get("values")
    if not isinstance(values, dict):
        return None
    kernel_s = out.get("kernel_seconds")
    return values, (float(kernel_s) if kernel_s is not None else None)


def _cpp_gpu_mst_edges(prepared, G, weight):
    cpp_graph = _get_cached_cpp_graph(G, prepared=prepared)
    if cpp_graph is None:
        return None
    import cpp_easygraph

    nodes = prepared.get("nodes", [])
    edge_slots = prepared.get("stamp", (False, 0, 0, 0))[2]
    if hasattr(cpp_easygraph, "cpp_gpu_mst_edges"):
        out = cpp_easygraph.cpp_gpu_mst_edges(cpp_graph, weight=weight)
        if isinstance(out, dict):
            edges = out.get("edges")
            if isinstance(edges, list):
                kernel_s = out.get("kernel_seconds")
                if (
                    edge_slots
                    and not edges
                    and (kernel_s is None or float(kernel_s) == 0.0)
                ):
                    return None
                normalized = []
                for e in edges:
                    if not isinstance(e, (list, tuple)) or len(e) < 3:
                        continue
                    normalized.append((e[0], e[1], float(e[2])))
                return normalized, (float(kernel_s) if kernel_s is not None else None)

    if hasattr(cpp_easygraph, "cpp_gpu_mst_index_edges"):
        out = cpp_easygraph.cpp_gpu_mst_index_edges(cpp_graph, weight=weight)
        if isinstance(out, dict):
            idx_edges = out.get("index_edges")
            if isinstance(idx_edges, list):
                kernel_s = out.get("kernel_seconds")
                if (
                    edge_slots
                    and not idx_edges
                    and (kernel_s is None or float(kernel_s) == 0.0)
                ):
                    return None
                normalized = []
                n = len(nodes)
                for e in idx_edges:
                    if not isinstance(e, (list, tuple)) or len(e) < 3:
                        continue
                    try:
                        iu = int(e[0])
                        iv = int(e[1])
                        w = float(e[2])
                    except Exception:
                        continue
                    if 0 <= iu < n and 0 <= iv < n:
                        normalized.append((nodes[iu], nodes[iv], w))
                return normalized, (float(kernel_s) if kernel_s is not None else None)

    return None


def _cpp_gpu_mst_tree(prepared, G, weight):
    cpp_graph = _get_cached_cpp_graph(G, prepared=prepared, directed_override=False)
    if cpp_graph is None:
        return None
    import cpp_easygraph

    if not hasattr(cpp_easygraph, "cpp_gpu_mst_tree"):
        return None
    edge_slots = prepared.get("stamp", (False, 0, 0, 0))[2]
    out = cpp_easygraph.cpp_gpu_mst_tree(cpp_graph, weight=weight)
    if not isinstance(out, dict):
        return None
    tree = _restore_bulk_mst_tree_contract(out.get("tree"), prepared)
    if tree is not None and hasattr(G, "edge_attr_dict_factory"):
        # Native results are ordinary Graph objects with a lazy edge payload.
        # Bind the input's factory before that payload exposes attributes.
        tree.edge_attr_dict_factory = G.edge_attr_dict_factory
    kernel_s = out.get("kernel_seconds")
    if edge_slots and tree is None and (kernel_s is None or float(kernel_s) == 0.0):
        return None
    return tree, (float(kernel_s) if kernel_s is not None else None)


def _cpp_gpu_clustering(prepared, G):
    cpp_graph = _get_cached_cpp_graph(G, prepared=prepared)
    if cpp_graph is None:
        return None
    import cpp_easygraph

    nodes = prepared.get("nodes", [])
    target_len = len(nodes)
    dict_attempted = False
    if _CPP_LCC_PREFER_DICT and hasattr(cpp_easygraph, "cpp_gpu_clustering"):
        dict_attempted = True
        out = cpp_easygraph.cpp_gpu_clustering(cpp_graph)
        if isinstance(out, dict):
            values = out.get("values")
            kernel_s = out.get("kernel_seconds")
            if isinstance(values, dict):
                if (
                    target_len > 0
                    and len(values) == 0
                    and (kernel_s is None or float(kernel_s) == 0.0)
                ):
                    return None
                return values, (float(kernel_s) if kernel_s is not None else None)

    if hasattr(cpp_easygraph, "cpp_gpu_clustering_dense"):
        out = cpp_easygraph.cpp_gpu_clustering_dense(cpp_graph)
        if isinstance(out, dict):
            dense = out.get("values_dense")
            if dense is not None:
                kernel_s = out.get("kernel_seconds")
                vals = _normalize_dense_array(
                    dense,
                    target_len,
                    dtype="float64",
                    allow_leading_sentinel=True,
                    result_name="LCC values_dense",
                )
                values = _DenseValueDict(
                    nodes,
                    vals,
                    node_to_idx=prepared.get("node_to_idx"),
                    dtype=float,
                )
                return values, (float(kernel_s) if kernel_s is not None else None)

    if dict_attempted or not hasattr(cpp_easygraph, "cpp_gpu_clustering"):
        return None
    out = cpp_easygraph.cpp_gpu_clustering(cpp_graph)
    if not isinstance(out, dict):
        return None
    values = out.get("values")
    if not isinstance(values, dict):
        return None
    kernel_s = out.get("kernel_seconds")
    return values, (float(kernel_s) if kernel_s is not None else None)


def _structural_nodes(prepared, nodes):
    all_nodes = prepared.get("nodes", [])
    if nodes is None:
        return None, all_nodes, prepared.get("node_to_idx")
    node_to_idx = prepared.get("node_to_idx", {})
    if node_to_idx is None and prepared.get("bulk_csr"):
        try:
            selected = [operator.index(nodes)]
        except TypeError:
            try:
                selected = list(dict.fromkeys(map(operator.index, nodes)))
            except TypeError:
                raise KeyError("bulk CSR node labels must be integers") from None
        node_count = int(prepared.get("node_count", 0))
        missing = [node for node in selected if node < 0 or node >= node_count]
        if missing:
            raise KeyError(f"nodes are not in graph: {missing[:5]}")
        return selected, selected, {node: i for i, node in enumerate(selected)}
    try:
        # Public node batches include tuples produced by iterator validation.
        if not isinstance(nodes, (list, tuple, range)) and nodes in node_to_idx:
            selected = [nodes]
            return selected, selected, {nodes: 0}
    except TypeError:
        pass
    selected = list(dict.fromkeys(nodes))
    missing = [node for node in selected if node not in node_to_idx]
    if missing:
        raise KeyError(f"nodes are not in graph: {missing[:5]}")
    return selected, selected, {node: i for i, node in enumerate(selected)}


def _edge_attr_weight(data, weight):
    if weight is None:
        return 1.0
    if isinstance(data, Mapping):
        try:
            return float(data.get(weight, 1))
        except Exception:
            return 1.0
    return 1.0


def _weighted_degree_values(G, target_nodes, weight):
    if _is_bulk_graph(G):
        dense = G.degree_values(weight=weight)
        if isinstance(target_nodes, range) and target_nodes == G.nodes:
            return dense
        return [float(dense[int(node)]) for node in target_nodes]
    adj = _adj_dict(G)
    directed = bool(G.is_directed())
    pred = getattr(G, "_pred", None)
    values = []
    for node in target_nodes:
        total = 0.0
        neighbors = adj.get(node, {})
        for data in neighbors.values():
            total += _edge_attr_weight(data, weight)
        if not directed and node in neighbors:
            total += _edge_attr_weight(neighbors[node], weight)
        if directed:
            if isinstance(pred, dict):
                for data in pred.get(node, {}).values():
                    total += _edge_attr_weight(data, weight)
            else:
                for _, nbrs in adj.items():
                    data = nbrs.get(node)
                    if data is not None:
                        total += _edge_attr_weight(data, weight)
        values.append(total)
    return values


def _neighbor_count_values(G, target_nodes):
    if _is_bulk_graph(G):
        # Only the zero/nonzero distinction is consumed by structural-hole
        # postprocessing. Total degree is sufficient even when reciprocal
        # directed edges would otherwise be deduplicated as neighbors.
        dense = G.nonisolated_mask()
        if isinstance(target_nodes, range) and target_nodes == G.nodes:
            return dense
        return [float(dense[int(node)]) for node in target_nodes]
    adj = _adj_dict(G)
    directed = bool(G.is_directed())
    pred = getattr(G, "_pred", None)
    counts = []
    for node in target_nodes:
        if directed and isinstance(pred, dict):
            nbrs = set(adj.get(node, {}).keys())
            nbrs.update(pred.get(node, {}).keys())
            counts.append(len(nbrs))
        elif directed:
            nbrs = set(adj.get(node, {}).keys())
            for src, out_nbrs in adj.items():
                if node in out_nbrs:
                    nbrs.add(src)
            counts.append(len(nbrs))
        else:
            counts.append(len(adj.get(node, {})))
    return counts


def _slice_dense_for_nodes(prepared, dense, selected_nodes, selected_index):
    import numpy as np

    all_nodes = prepared.get("nodes", [])
    full = np.asarray(dense, dtype=np.float64).reshape(-1)
    if selected_nodes is all_nodes:
        return _DenseValueDict(
            all_nodes,
            full,
            node_to_idx=prepared.get("node_to_idx"),
            dtype=float,
        )
    if len(selected_nodes) == len(all_nodes) and all(
        a == b for a, b in zip(selected_nodes, all_nodes)
    ):
        return _DenseValueDict(
            all_nodes,
            full,
            node_to_idx=prepared.get("node_to_idx"),
            dtype=float,
        )
    node_to_idx = prepared.get("node_to_idx", {})
    values = np.empty(len(selected_nodes), dtype=np.float64)
    if node_to_idx is None and prepared.get("bulk_csr"):
        for i, node in enumerate(selected_nodes):
            values[i] = full[int(node)]
    else:
        for i, node in enumerate(selected_nodes):
            values[i] = full[int(node_to_idx[node])]
    return _DenseValueDict(
        selected_nodes, values, node_to_idx=selected_index, dtype=float
    )


def _cpp_gpu_structural_dense(prepared, G, metric, nodes, weight):
    cpp_nodes_arg, selected_nodes, selected_index = _structural_nodes(prepared, nodes)
    cpp_graph = _get_cached_cpp_graph(G, prepared=prepared)
    if cpp_graph is None:
        return None
    import cpp_easygraph
    import numpy as np

    fn_name = f"cpp_gpu_{metric}_dense"
    fn = getattr(cpp_easygraph, fn_name, None)
    if fn is None:
        return None

    out = fn(cpp_graph, nodes=cpp_nodes_arg, weight=weight)
    if not isinstance(out, dict):
        return None
    dense = out.get("values_dense")
    if dense is None:
        return None
    all_nodes = prepared.get("nodes", [])
    values = _normalize_dense_array(
        dense,
        len(all_nodes),
        dtype="float64",
        allow_leading_sentinel=True,
        result_name=f"{metric} values_dense",
    )
    if bool(prepared.get("directed", G.is_directed())):
        counts = np.asarray(_neighbor_count_values(G, all_nodes), dtype=np.int64)
        if metric in {"effective_size", "constraint"}:
            values[counts == 0] = np.nan
        elif metric == "hierarchy":
            values[counts == 0] = 0.0
    result = _slice_dense_for_nodes(prepared, values, selected_nodes, selected_index)
    kernel_s = out.get("kernel_seconds")
    return result, (float(kernel_s) if kernel_s is not None else None)


def _cpp_gpu_connected_component_labels(prepared, G, directed):
    cpp_graph = _get_cached_cpp_graph(
        G, prepared=prepared, directed_override=bool(directed)
    )
    if cpp_graph is None:
        return None
    import cpp_easygraph

    nodes = prepared.get("nodes", [])
    target_len = len(nodes)
    dict_attempted = False
    if _CPP_CC_PREFER_DICT and hasattr(
        cpp_easygraph, "cpp_gpu_connected_component_labels"
    ):
        dict_attempted = True
        out = cpp_easygraph.cpp_gpu_connected_component_labels(
            cpp_graph, directed=bool(directed)
        )
        if isinstance(out, dict):
            labels = out.get("labels")
            kernel_s = out.get("kernel_seconds")
            if isinstance(labels, dict):
                if (
                    target_len > 0
                    and len(labels) == 0
                    and (kernel_s is None or float(kernel_s) == 0.0)
                ):
                    return None
                return labels, (float(kernel_s) if kernel_s is not None else None)

    if hasattr(cpp_easygraph, "cpp_gpu_connected_component_labels_dense"):
        out = cpp_easygraph.cpp_gpu_connected_component_labels_dense(
            cpp_graph, directed=bool(directed)
        )
        if isinstance(out, dict):
            dense = out.get("labels_dense")
            if dense is not None:
                kernel_s = out.get("kernel_seconds")
                if prepared.get("bulk_csr"):
                    raw = _normalize_dense_labels(
                        dense,
                        target_len,
                        allow_leading_sentinel=True,
                    )
                    labels = _DenseValueDict(
                        nodes,
                        raw,
                        node_to_idx=None,
                        dtype="int32",
                    )
                else:
                    raw = _normalize_dense_vector(
                        dense,
                        target_len,
                        allow_leading_sentinel=True,
                        result_name="connected-component labels_dense",
                    )
                    labels = dict(zip(nodes, (int(v) for v in raw)))
                return labels, (float(kernel_s) if kernel_s is not None else None)

    if dict_attempted or not hasattr(
        cpp_easygraph, "cpp_gpu_connected_component_labels"
    ):
        return None
    out = cpp_easygraph.cpp_gpu_connected_component_labels(
        cpp_graph, directed=bool(directed)
    )
    if not isinstance(out, dict):
        return None
    labels = out.get("labels")
    if not isinstance(labels, dict):
        return None
    kernel_s = out.get("kernel_seconds")
    return labels, (float(kernel_s) if kernel_s is not None else None)


def _index_to_node_list(prepared, G):
    nodes = prepared.get("nodes", ())
    if isinstance(nodes, range):
        return nodes
    idx_map = getattr(G, "index2node", None)
    if isinstance(idx_map, dict) and idx_map:
        out = []
        i = 0
        while i in idx_map:
            out.append(idx_map[i])
            i += 1
        if len(out) == len(nodes):
            return out
    return nodes


def _dense_shape_message(result_name, expected_shapes, actual_shape):
    expected = " or ".join(str(tuple(shape)) for shape in expected_shapes)
    return (
        f"EGGPU {result_name} returned invalid dense shape {tuple(actual_shape)}; "
        f"expected {expected}"
    )


def _normalize_dense_vector(
    raw_values,
    target_len,
    *,
    allow_leading_sentinel=False,
    result_name="dense vector",
):
    values = _normalize_dense_array(
        raw_values,
        target_len,
        dtype=None,
        allow_leading_sentinel=allow_leading_sentinel,
        result_name=result_name,
    )
    return values.tolist()


def _normalize_dense_array(
    raw_values,
    target_len,
    dtype="float64",
    *,
    allow_leading_sentinel=False,
    result_name="dense vector",
):
    import numpy as np

    try:
        arr = np.asarray(raw_values, dtype=dtype)
    except Exception as exc:
        raise _DenseResultShapeError(
            f"EGGPU {result_name} could not be converted to a one-dimensional "
            f"dense result: {exc}"
        ) from exc

    exact_shape = (int(target_len),)
    sentinel_shape = (int(target_len) + 1,)
    if arr.ndim == 1 and arr.shape == exact_shape:
        return arr
    if allow_leading_sentinel and arr.ndim == 1 and arr.shape == sentinel_shape:
        return arr[1:]

    expected_shapes = [exact_shape]
    if allow_leading_sentinel:
        expected_shapes.append(sentinel_shape)
    raise _DenseResultShapeError(
        _dense_shape_message(result_name, expected_shapes, arr.shape)
    )


def _normalize_dense_matrix(
    raw_values,
    source_count,
    target_len,
    dtype="float64",
    *,
    allow_leading_sentinel=False,
    result_name="multi-source dense result",
):
    import numpy as np

    try:
        arr = np.asarray(raw_values, dtype=dtype)
    except Exception as exc:
        raise _DenseResultShapeError(
            f"EGGPU {result_name} could not be converted to a two-dimensional "
            f"dense result: {exc}"
        ) from exc

    exact_shape = (int(source_count), int(target_len))
    sentinel_shape = (int(source_count), int(target_len) + 1)
    if arr.ndim == 2 and arr.shape == exact_shape:
        return arr
    if allow_leading_sentinel and arr.ndim == 2 and arr.shape == sentinel_shape:
        return arr[:, 1:]

    expected_shapes = [exact_shape]
    if allow_leading_sentinel:
        expected_shapes.append(sentinel_shape)
    raise _DenseResultShapeError(
        _dense_shape_message(result_name, expected_shapes, arr.shape)
    )


def _normalize_dense_labels(
    raw_values,
    target_len,
    *,
    allow_leading_sentinel=False,
    result_name="connected-component labels_dense",
):
    return _normalize_dense_array(
        raw_values,
        target_len,
        dtype="int32",
        allow_leading_sentinel=allow_leading_sentinel,
        result_name=result_name,
    )


def _components_from_dense_labels(prepared, dense_labels):
    import numpy as np

    nodes = prepared.get("nodes", [])
    labels = _normalize_dense_labels(
        dense_labels,
        len(nodes),
        allow_leading_sentinel=True,
        result_name="connected-component labels_dense",
    )

    if prepared.get("bulk_csr"):
        return _DenseComponentCollection(nodes, labels)

    valid = labels >= 0
    if not bool(valid.any()):
        return [{node} for node in nodes]

    max_label = int(labels[valid].max())
    if max_label <= max(1, len(nodes) * 2):
        counts = np.bincount(labels[valid], minlength=max_label + 1)
    else:
        uniq, cnt = np.unique(labels[valid], return_counts=True)
        counts = dict(zip((int(x) for x in uniq), (int(x) for x in cnt)))

    components = []
    grouped = {}
    next_singleton = max_label + 1
    for idx, node in enumerate(nodes):
        lab = int(labels[idx]) if idx < len(labels) else -1
        if lab < 0:
            lab = next_singleton
            next_singleton += 1
            components.append({node})
            continue
        count = (
            int(counts[lab])
            if not isinstance(counts, dict)
            else int(counts.get(lab, 0))
        )
        if count <= 1:
            components.append({node})
        else:
            grouped.setdefault(lab, []).append(node)
    for members in grouped.values():
        components.append(set(members))
    return components


def _cpp_gpu_connected_component_labels_dense(prepared, G, directed):
    cpp_graph = _get_cached_cpp_graph(
        G, prepared=prepared, directed_override=bool(directed)
    )
    if cpp_graph is None:
        return None
    import cpp_easygraph

    if not hasattr(cpp_easygraph, "cpp_gpu_connected_component_labels_dense"):
        return None
    out = cpp_easygraph.cpp_gpu_connected_component_labels_dense(
        cpp_graph, directed=bool(directed)
    )
    if not isinstance(out, dict):
        return None
    dense = out.get("labels_dense")
    if dense is None:
        return None
    nodes = prepared.get("nodes", [])
    kernel_s = out.get("kernel_seconds")
    labels = _normalize_dense_labels(
        dense,
        len(nodes),
        allow_leading_sentinel=True,
    )
    return labels, (float(kernel_s) if kernel_s is not None else None)


def _cpp_gpu_connected_components_sets(prepared, G, directed):
    cpp_graph = _get_cached_cpp_graph(
        G, prepared=prepared, directed_override=bool(directed)
    )
    if cpp_graph is None:
        return None
    import cpp_easygraph

    if not hasattr(cpp_easygraph, "cpp_gpu_connected_components_sets"):
        return None
    out = cpp_easygraph.cpp_gpu_connected_components_sets(
        cpp_graph, directed=bool(directed)
    )
    if not isinstance(out, dict):
        return None
    components = out.get("components")
    if components is None or (prepared.get("node_count") and not components):
        return None
    kernel_s = out.get("kernel_seconds")
    return components, (float(kernel_s) if kernel_s is not None else None)


def _cpp_host_connected_components_sets(prepared, G, directed):
    cpp_graph = _get_cached_cpp_graph(
        G,
        prepared=prepared,
        directed_override=bool(directed),
        host_mode=True,
    )
    if cpp_graph is None:
        return None
    import cpp_easygraph

    if directed:
        if not hasattr(cpp_easygraph, "cpp_strongly_connected_components"):
            return None
        fn = lambda: cpp_easygraph.cpp_strongly_connected_components(cpp_graph)
    else:
        if not hasattr(cpp_easygraph, "cpp_connected_components_undirected"):
            return None
        fn = lambda: cpp_easygraph.cpp_connected_components_undirected(cpp_graph)
    t0 = time.perf_counter()
    out = _temporarily_disable_gpu_env(fn)
    elapsed = time.perf_counter() - t0
    if out is None or (prepared.get("node_count") and not out):
        return None
    return list(out), elapsed


def _cpp_gpu_multi_source_dijkstra(prepared, G, sources, weight, target):
    if cuda_devices_hidden():
        import cpp_easygraph

        # Direct compatibility calls can still use the native host matrix.
        if gpu_runtime_enabled() or hasattr(cpp_easygraph, "cpp_dijkstra_multisource"):
            return _cpp_host_multi_source_dijkstra(prepared, G, sources, weight, target)
    cpp_graph = _get_cached_cpp_graph(G, prepared=prepared)
    if cpp_graph is None:
        return None

    source_list = list(sources)
    nodes = _index_to_node_list(prepared, G)
    if weight is not None or len(source_list) * len(nodes) <= _BFS_MAX_CELLS:
        return _cpp_dijkstra_batch(
            prepared, cpp_graph, nodes, source_list, weight, target
        )

    import numpy as np

    limit = _BFS_MAX_CELLS // len(nodes)
    if not limit:
        raise OverflowError("One BFS row exceeds the CUDA conversion limit")
    # Keep one output matrix and at most one native batch in memory.
    values = None
    seconds = 0.0
    for start in range(0, len(source_list), limit):
        batch = source_list[start : start + limit]
        hit = _cpp_dijkstra_batch(prepared, cpp_graph, nodes, batch, weight, target)
        if hit is None:
            return None
        rows, elapsed = hit
        if values is None:
            if isinstance(rows, dict):
                values = {}
            else:
                values = np.empty((len(source_list), len(nodes)))
        if isinstance(rows, dict) != isinstance(values, dict):
            raise _DenseResultShapeError("Inconsistent native BFS batch results")
        if isinstance(rows, dict):
            values.update(rows)
        else:
            values[start : start + len(batch)] = rows.to_numpy()
        del hit, rows
        seconds = None if seconds is None or elapsed is None else seconds + elapsed
    if isinstance(values, dict):
        return values, seconds
    return (
        _DenseMultiSourceSSSPDict(
            source_list, nodes, values, node_to_idx=prepared.get("node_to_idx")
        ),
        seconds,
    )


def _cpp_dijkstra_batch(prepared, cpp_graph, nodes, source_list, weight, target):
    import cpp_easygraph

    if hasattr(cpp_easygraph, "cpp_gpu_dijkstra_multisource_dense"):
        out = cpp_easygraph.cpp_gpu_dijkstra_multisource_dense(
            cpp_graph,
            source_list,
            weight=weight,
            target=target,
        )
        if isinstance(out, dict):
            dense = out.get("values_dense")
            kernel_s = out.get("kernel_seconds")
            if dense is not None:
                result = _DenseMultiSourceSSSPDict(
                    source_list,
                    nodes,
                    dense,
                    node_to_idx=prepared.get("node_to_idx"),
                    allow_leading_sentinel=True,
                    result_name="Dijkstra multi-source values_dense",
                )
                return result, (float(kernel_s) if kernel_s is not None else None)

    if not hasattr(cpp_easygraph, "cpp_dijkstra_multisource"):
        return None
    t0 = time.perf_counter()
    out = cpp_easygraph.cpp_dijkstra_multisource(
        cpp_graph,
        source_list,
        weight=weight,
        target=target,
    )
    if out is None:
        return None
    if isinstance(out, dict):
        kernel_s = out.get("kernel_seconds")
        out = out.get("values")
    else:
        kernel_s = time.perf_counter() - t0
    if kernel_s is not None:
        kernel_s = float(kernel_s)
    if isinstance(out, dict):
        return out, kernel_s
    result = _DenseMultiSourceSSSPDict(
        source_list,
        nodes,
        out,
        node_to_idx=prepared.get("node_to_idx"),
        allow_leading_sentinel=True,
        result_name="Dijkstra multi-source values",
    )
    return result, kernel_s


def _cpp_gpu_multi_source_bellman_ford(prepared, G, sources, weight, target):
    cpp_graph = _get_cached_cpp_graph(G, prepared=prepared)
    if cpp_graph is None:
        return None
    import cpp_easygraph

    if not hasattr(cpp_easygraph, "cpp_gpu_bellman_ford_multisource_dense"):
        return None

    source_list = list(sources)
    nodes = _index_to_node_list(prepared, G)
    out = cpp_easygraph.cpp_gpu_bellman_ford_multisource_dense(
        cpp_graph,
        source_list,
        weight=weight,
        target=target,
    )
    if not isinstance(out, dict):
        return None
    dense = out.get("values_dense")
    kernel_s = out.get("kernel_seconds")
    if dense is None:
        return None
    result = _DenseMultiSourceSSSPDict(
        source_list,
        nodes,
        dense,
        node_to_idx=prepared.get("node_to_idx"),
        allow_leading_sentinel=True,
        result_name="Bellman-Ford multi-source values_dense",
    )
    return result, (float(kernel_s) if kernel_s is not None else None)


def _cpp_host_multi_source_dijkstra(prepared, G, sources, weight, target):
    cpp_graph = _get_cached_cpp_graph(G, prepared=prepared, host_mode=True)
    if cpp_graph is None:
        return None
    import cpp_easygraph

    if not hasattr(cpp_easygraph, "cpp_dijkstra_multisource"):
        return None

    source_list = list(sources)
    nodes = _index_to_node_list(prepared, G)
    t0 = time.perf_counter()
    out = _temporarily_disable_gpu_env(
        lambda: cpp_easygraph.cpp_dijkstra_multisource(
            cpp_graph,
            source_list,
            weight=weight,
            target=target,
        )
    )
    kernel_s = time.perf_counter() - t0
    if out is None:
        return None
    if isinstance(out, dict):
        reported_kernel = out.get("kernel_seconds")
        out = out.get("values")
        if reported_kernel is not None:
            kernel_s = float(reported_kernel)
    if isinstance(out, dict):
        return out, kernel_s

    result = _DenseMultiSourceSSSPDict(
        source_list,
        nodes,
        out,
        node_to_idx=prepared.get("node_to_idx"),
        allow_leading_sentinel=True,
        result_name="host Dijkstra multi-source values",
    )
    return result, kernel_s


def _cpp_gpu_k_core(prepared, G):
    cpp_graph = _get_cached_cpp_graph(G, prepared=prepared)
    if cpp_graph is None:
        return None
    import cpp_easygraph

    if hasattr(cpp_easygraph, "cpp_gpu_k_core"):
        out = cpp_easygraph.cpp_gpu_k_core(cpp_graph)
        if isinstance(out, dict):
            dense = out.get("values_dense")
            if dense is not None:
                nodes = prepared.get("nodes", [])
                arr = _normalize_dense_array(
                    dense,
                    len(nodes),
                    dtype="int32",
                    allow_leading_sentinel=True,
                    result_name="k-core values_dense",
                )
                kernel_s = out.get("kernel_seconds")
                return arr, (float(kernel_s) if kernel_s is not None else None)

    if not hasattr(cpp_easygraph, "cpp_k_core"):
        return None
    t0 = time.perf_counter()
    out = cpp_easygraph.cpp_k_core(cpp_graph)
    kernel_s = time.perf_counter() - t0
    if out is None:
        return None
    nodes = prepared.get("nodes", [])
    values = _normalize_dense_vector(
        out,
        len(nodes),
        allow_leading_sentinel=True,
        result_name="k-core values",
    )
    normalized = [int(v) for v in values]
    return normalized, kernel_s


def _cpp_host_k_core(prepared, G):
    cpp_graph = _get_cached_cpp_graph(G, prepared=prepared, host_mode=True)
    if cpp_graph is None:
        return None
    import cpp_easygraph

    fn = getattr(cpp_easygraph, "cpp_cpu_k_core", None)
    if fn is None:
        fn = getattr(cpp_easygraph, "cpp_k_core", None)
    if fn is None:
        return None
    t0 = time.perf_counter()
    if getattr(cpp_easygraph, "cpp_cpu_k_core", None) is not None:
        out = fn(cpp_graph)
    else:
        out = _temporarily_disable_gpu_env(lambda: fn(cpp_graph))
    elapsed = time.perf_counter() - t0
    if out is None:
        return None
    nodes = prepared.get("nodes", [])
    values = _normalize_dense_array(
        out,
        len(nodes),
        dtype="int64",
        allow_leading_sentinel=True,
        result_name="host k-core values",
    )
    return values, elapsed


def _cpp_gpu_betweenness(prepared, G, weight, sources, normalized, endpoints):
    cpp_graph = _get_cached_cpp_graph(G, prepared=prepared)
    if cpp_graph is None:
        return None
    import cpp_easygraph

    if not hasattr(cpp_easygraph, "cpp_betweenness_centrality"):
        return None
    t0 = time.perf_counter()
    out = cpp_easygraph.cpp_betweenness_centrality(
        cpp_graph,
        weight=weight,
        cutoff=None,
        sources=sources,
        normalized=bool(normalized),
        endpoints=bool(endpoints),
    )
    kernel_s = time.perf_counter() - t0
    if out is None:
        return None
    if isinstance(out, dict):
        kernel_s = float(out.get("kernel_seconds", kernel_s))
        out = out.get("values_dense")
        if out is None:
            return None
    nodes = prepared.get("nodes", [])
    values = _normalize_dense_array(
        out,
        len(nodes),
        dtype="float64",
        allow_leading_sentinel=True,
        result_name="betweenness values_dense",
    )
    return values, kernel_s


def _cpp_gpu_closeness(prepared, G, weight, sources):
    cpp_graph = _get_cached_cpp_graph(G, prepared=prepared)
    if cpp_graph is None:
        return None
    import cpp_easygraph

    if not hasattr(cpp_easygraph, "cpp_closeness_centrality"):
        return None
    t0 = time.perf_counter()
    out = cpp_easygraph.cpp_closeness_centrality(
        cpp_graph,
        weight=weight,
        cutoff=None,
        sources=sources,
    )
    kernel_s = time.perf_counter() - t0
    if out is None:
        return None
    if isinstance(out, dict):
        kernel_s = float(out.get("kernel_seconds", kernel_s))
        out = out.get("values_dense")
        if out is None:
            return None
    if sources is None:
        target_len = len(prepared.get("nodes", []))
    else:
        try:
            target_len = len(sources)
        except TypeError:
            target_len = len(tuple(sources))
    values = _normalize_dense_array(
        out,
        target_len,
        dtype="float64",
        allow_leading_sentinel=True,
        result_name="closeness values_dense",
    )
    return values, kernel_s


def _adj_dict(G):
    if hasattr(G, "_adj"):
        # Native MSTs store their edges separately until the first read.
        materialize = getattr(G, "_materialize_lazy_edges", None)
        if materialize is not None:
            materialize()
        return G._adj
    return G.adj


def _mix64(h, x):
    h ^= (int(x) + 0x9E3779B97F4A7C15 + ((h << 6) & _HASH_MASK) + (h >> 2)) & _HASH_MASK
    return h & _HASH_MASK


def _graph_stamp(G):
    """Fast graph fingerprint for cache validation.

    This is O(|V|) and intentionally avoids scanning all edges.
    """
    adj = _adj_dict(G)
    directed = bool(G.is_directed())
    node_count = len(adj)
    edge_slots = 0
    h = 1469598103934665603

    for i, (u, nbrs) in enumerate(adj.items()):
        deg = len(nbrs)
        edge_slots += deg
        h = _mix64(h, hash(u))
        h = _mix64(h, deg)
        if i < 32:
            j = 0
            for v in nbrs:
                h = _mix64(h, hash(v))
                j += 1
                if j >= 4:
                    break
    return (directed, node_count, edge_slots, h)


def _prepared_graph_usable(G, prepared):
    if not isinstance(prepared, dict):
        return False
    if bool(G.is_directed()) != bool(prepared.get("directed")):
        return False
    if _is_bulk_graph(G):
        return prepared.get("bulk_signature") == getattr(
            G, "_eggpu_bulk_signature", None
        )
    mutation_generation = getattr(G, "_mutation_generation", None)
    if (
        mutation_generation is not None
        and prepared.get("mutation_generation") != mutation_generation
    ):
        return False
    adj = _adj_dict(G)
    if len(adj) != int(prepared.get("node_count", -1)):
        return False
    reuse_hits = int(prepared.get("reuse_hits", 0)) + 1
    prepared["reuse_hits"] = reuse_hits
    if reuse_hits % _GRAPH_CTX_VALIDATE_EVERY != 0:
        return True
    return prepared.get("stamp") == _graph_stamp(G)


def _prepare_graph_cache(G):
    cache = None if _GRAPH_CONTEXT_CACHE_DISABLED else _graph_cache_dict(G)
    prepared = cache.get(_PREPARED_CACHE_KEY) if cache is not None else None
    if prepared is not None and _prepared_graph_usable(G, prepared):
        return prepared

    if _is_bulk_graph(G):
        directed = bool(G.is_directed())
        node_count = int(len(G))
        edge_slots = int(getattr(G, "num_entries", 0))
        signature = getattr(G, "_eggpu_bulk_signature", None)
        stamp = (
            directed,
            node_count,
            edge_slots,
            hash(signature) & _HASH_MASK,
        )
        metadata = getattr(G, "metadata", {})
        graph_stats = adaptive_policy.GraphStats(
            directed=directed,
            node_count=node_count,
            edge_slots=edge_slots,
            max_degree=int(metadata.get("max_degree", 0)),
            nonzero_degree_nodes=int(metadata.get("nonzero_degree_nodes", 0)),
            avg_degree=(float(edge_slots) / float(node_count) if node_count else 0.0),
        )
        prepared = {
            "ctx_id": time.time_ns(),
            "stamp": stamp,
            "bulk_csr": True,
            "bulk_signature": signature,
            "node_count": node_count,
            "graph_stats": graph_stats,
            "directed": directed,
            "nodes": G.nodes,
            "node_to_idx": None,
            "reuse_hits": 0,
            "mutation_generation": None,
        }
        if cache is not None:
            cache[_PREPARED_CACHE_KEY] = prepared
        return prepared

    stamp = _graph_stamp(G)
    if getattr(G.nodes, "_implicit_range", False):
        nodes = G.nodes.keys()
        node_to_idx = _IdentityIndexDict(len(nodes))
    else:
        nodes = list(G.nodes.keys()) if hasattr(G.nodes, "keys") else list(G.nodes)
        node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    directed = bool(G.is_directed())
    graph_stats = (
        adaptive_policy.build_graph_stats(G, _adj_dict, stamp)
        if adaptive_policy.policy_enabled()
        else None
    )

    prepared = {
        "ctx_id": time.time_ns(),
        "stamp": stamp,
        "node_count": len(nodes),
        "graph_stats": graph_stats,
        "directed": directed,
        "nodes": nodes,
        "node_to_idx": node_to_idx,
        "reuse_hits": 0,
        "mutation_generation": getattr(G, "_mutation_generation", None),
    }
    if cache is not None:
        cache[_PREPARED_CACHE_KEY] = prepared
    return prepared


def _graph_context(G):
    prepared = _prepare_graph_cache(G)
    if prepared["node_count"]:
        _require_native_cuda()
    return prepared


def _cache_key(name, *parts):
    out = [name]
    for p in parts:
        if isinstance(p, float):
            out.append(round(float(p), 12))
        else:
            out.append(p)
    return tuple(out)


def _allow_result_cache(prepared):
    if not _RESULT_CACHE_ENABLED:
        return False
    nodes = prepared.get("nodes")
    if nodes is None:
        return False
    if _RESULT_CACHE_MAX_NODES > 0 and len(nodes) > _RESULT_CACHE_MAX_NODES:
        return False
    return True


def _copy_for_return(obj):
    if not _RESULT_CACHE_RETURN_COPY:
        return obj
    return copy.deepcopy(obj)


def _result_cache_get(prepared, key):
    if not _RESULT_CACHE_ENABLED:
        return None
    cache = prepared.get("result_cache")
    if not isinstance(cache, dict):
        return None
    entry = cache.get(key)
    if entry is None:
        return None
    return _copy_for_return(entry.get("result")), entry.get("kernel")


def _result_cache_put(prepared, key, result, kernel):
    if not _allow_result_cache(prepared):
        return
    cache = prepared.get("result_cache")
    if not isinstance(cache, dict):
        cache = {}
        prepared["result_cache"] = cache
    order = prepared.get("result_cache_order")
    if not isinstance(order, list):
        order = []
        prepared["result_cache_order"] = order
    # The cache owns a private snapshot.  Returning the same mutable object to
    # the caller would let ordinary result mutation corrupt a later call.
    cache[key] = {"result": _copy_for_return(result), "kernel": kernel}
    if key in order:
        order.remove(key)
    order.append(key)
    while len(order) > _RESULT_CACHE_MAX_ITEMS:
        old = order.pop(0)
        cache.pop(old, None)


def pagerank(G, alpha=0.85, max_iter=200, eps=1e-6, weight=None):
    prepared = _graph_context(G)
    if (
        prepared.get("bulk_csr")
        and weight is not None
        and not _bulk_weight_available(G, weight)
    ):
        raise NotImplementedError(
            "weighted PageRank requires an EGGPU CSR artifact containing "
            f"the {weight!r} edge attribute"
        )
    cache_key = _cache_key(
        "pagerank",
        bool(prepared["directed"]),
        alpha,
        int(max_iter),
        eps,
        str(weight),
    )
    cached = _result_cache_get(prepared, cache_key)
    if cached is not None:
        result, kernel_s = cached
        set_last_kernel_time("pagerank", kernel_s)
        return result

    nodes = prepared["nodes"]
    if not nodes:
        set_last_kernel_time("pagerank", 0.0)
        return {}

    cpp_hit = _cpp_gpu_pagerank(
        prepared,
        G,
        alpha=alpha,
        max_iter=max_iter,
        eps=eps,
        weight=weight,
    )
    if cpp_hit is None:
        raise RuntimeError("native CUDA PageRank backend unavailable")
    result, kernel_s = cpp_hit
    set_last_kernel_time("pagerank", kernel_s)
    _result_cache_put(prepared, cache_key, result, kernel_s)
    return result


def minimum_spanning_tree_edges(G, weight="weight"):
    prepared = _graph_context(G)
    cache_key = _cache_key("mst_edges", bool(prepared["directed"]), str(weight))
    cached = _result_cache_get(prepared, cache_key)
    if cached is not None:
        result, kernel_s = cached
        set_last_kernel_time("mst", kernel_s)
        return result

    nodes = prepared["nodes"]
    if not nodes:
        set_last_kernel_time("mst", 0.0)
        return []

    cpp_hit = _cpp_gpu_mst_edges(prepared, G, weight=weight)
    if cpp_hit is None:
        raise RuntimeError("native CUDA MST backend unavailable")
    edges, kernel_s = cpp_hit
    set_last_kernel_time("mst", kernel_s)
    _result_cache_put(prepared, cache_key, edges, kernel_s)
    return edges


def minimum_spanning_tree(G, weight="weight"):
    prepared = _graph_context(G)
    cache_key = _cache_key("mst_tree", bool(prepared["directed"]), str(weight))
    cached = _result_cache_get(prepared, cache_key)
    if cached is not None:
        result, kernel_s = cached
        set_last_kernel_time("mst", kernel_s)
        return result

    try:
        cpp_hit = _cpp_gpu_mst_tree(prepared, G, weight=weight)
        if cpp_hit is not None:
            tree, kernel_s = cpp_hit
            if tree is not None:
                set_last_kernel_time("mst", kernel_s)
                _result_cache_put(prepared, cache_key, tree, kernel_s)
                return tree
    except Exception:
        pass

    edges = minimum_spanning_tree_edges(G, weight=weight)
    kernel_s = get_last_kernel_time("mst")
    try:
        import easygraph as eg

        T = eg.Graph()
        if hasattr(G, "edge_attr_dict_factory"):
            T.edge_attr_dict_factory = G.edge_attr_dict_factory
        nodes = prepared.get("nodes", [])
        T._adj = {n: {} for n in nodes}
        T._node = {n: {} for n in nodes}
        T._node_index = {n: i for i, n in enumerate(nodes)}
        T._id = len(nodes)
        adj = T._adj
        for u, v, w in edges:
            attr = T._new_edge_attr_dict({weight: w})
            adj[u][v] = attr
            adj[v][u] = attr
        T.cache = {}
    except Exception:
        T = G.__class__()
        if hasattr(G, "_copy_edge_attr_factory_to"):
            G._copy_edge_attr_factory_to(T)
        if edges:
            T.add_weighted_edges_from(edges, weight=weight)
        if len(T) < len(G):
            T.add_nodes_from(node for node in G.nodes if node not in T)
    _result_cache_put(prepared, cache_key, T, kernel_s)
    return T


def clustering(G):
    prepared = _graph_context(G)
    cache_key = _cache_key("lcc", bool(prepared["directed"]))
    cached = _result_cache_get(prepared, cache_key)
    if cached is not None:
        values, kernel_s = cached
        set_last_kernel_time("lcc", kernel_s)
        return values

    nodes = prepared["nodes"]
    values = {} if prepared.get("bulk_csr") else {node: 0.0 for node in nodes}
    if not nodes:
        set_last_kernel_time("lcc", 0.0)
        return values

    cpp_hit = _cpp_gpu_clustering(prepared, G)
    if cpp_hit is None:
        raise RuntimeError("native CUDA clustering backend unavailable")
    values, kernel_s = cpp_hit
    set_last_kernel_time("lcc", kernel_s)
    _result_cache_put(prepared, cache_key, values, kernel_s)
    return values


def connected_component_labels(G, directed):
    prepared = _graph_context(G)
    cache_key = _cache_key("components", bool(directed))
    cached = _result_cache_get(prepared, cache_key)
    if cached is not None:
        labels, kernel_s = cached
        set_last_kernel_time("scc" if directed else "cc", kernel_s)
        return labels

    nodes = prepared["nodes"]
    labels = None if prepared.get("bulk_csr") else {node: -1 for node in nodes}
    if not nodes:
        set_last_kernel_time("scc" if directed else "cc", 0.0)
        return {} if labels is None else labels

    cpp_hit = _cpp_gpu_connected_component_labels(
        prepared,
        G,
        directed=bool(directed),
    )
    if cpp_hit is None or not cpp_hit[0]:
        raise RuntimeError("native CUDA component backend unavailable")
    labels, kernel_s = cpp_hit
    set_last_kernel_time("scc" if directed else "cc", kernel_s)
    _result_cache_put(prepared, cache_key, labels, kernel_s)
    return labels


def connected_components(G, directed=False):
    prepared = _graph_context(G)
    cache_key = _cache_key("component_sets", bool(directed))
    cached = _result_cache_get(prepared, cache_key)
    kernel_key = "scc" if directed else "cc"
    if cached is not None:
        groups, kernel_s = cached
        set_last_kernel_time(kernel_key, kernel_s)
        return groups

    if directed and adaptive_policy.prefer_scc_host(prepared):
        try:
            host_hit = _cpp_host_connected_components_sets(
                prepared,
                G,
                directed=True,
            )
        except Exception:
            host_hit = None
        if host_hit is not None:
            out, kernel_s = host_hit
            set_last_kernel_time(kernel_key, kernel_s)
            _result_cache_put(prepared, cache_key, out, kernel_s)
            return out

    dense_kernel_s = None
    if prepared.get("bulk_csr") or adaptive_policy.prefer_dense_component_return(
        prepared, directed
    ):
        try:
            dense_hit = _cpp_gpu_connected_component_labels_dense(
                prepared,
                G,
                directed=bool(directed),
            )
        except _DenseResultShapeError:
            raise
        except Exception:
            if prepared.get("bulk_csr") or gpu_strict_errors():
                raise
            dense_hit = None
        if dense_hit is not None:
            dense_labels, dense_kernel_s = dense_hit
            out = _components_from_dense_labels(prepared, dense_labels)
            set_last_kernel_time(kernel_key, dense_kernel_s)
            _result_cache_put(prepared, cache_key, out, dense_kernel_s)
            return out

    try:
        set_hit = _cpp_gpu_connected_components_sets(
            prepared,
            G,
            directed=bool(directed),
        )
    except Exception:
        if prepared.get("bulk_csr") or gpu_strict_errors():
            raise
        set_hit = None
    if set_hit is not None:
        out, kernel_s = set_hit
        set_last_kernel_time(kernel_key, kernel_s)
        _result_cache_put(prepared, cache_key, out, kernel_s)
        return out

    try:
        dense_hit = _cpp_gpu_connected_component_labels_dense(
            prepared,
            G,
            directed=bool(directed),
        )
    except _DenseResultShapeError:
        raise
    except Exception:
        if prepared.get("bulk_csr") or gpu_strict_errors():
            raise
        dense_hit = None
    if dense_hit is not None:
        dense_labels, dense_kernel_s = dense_hit
        out = _components_from_dense_labels(prepared, dense_labels)
        set_last_kernel_time(kernel_key, dense_kernel_s)
        _result_cache_put(prepared, cache_key, out, dense_kernel_s)
        return out

    labels = connected_component_labels(G, directed=bool(directed))
    groups = {}
    for node, lab in labels.items():
        groups.setdefault(int(lab), set()).add(node)
    out = list(groups.values())
    kernel_s = (
        dense_kernel_s
        if dense_kernel_s is not None
        else get_last_kernel_time(kernel_key)
    )
    _result_cache_put(prepared, cache_key, out, kernel_s)
    return out


def _solve_paths(prepared, G, sources, weight, bellman):
    if bellman:
        hit = _cpp_gpu_multi_source_bellman_ford(
            prepared, G, sources=sources, weight=weight, target=None
        )
        if hit is None:
            raise RuntimeError(
                "bellman_ford backend unavailable:"
                " cpp_gpu_bellman_ford_multisource_dense not found"
            )
        return hit

    # Host Dijkstra is only a fast path for weighted distances.
    if weight is not None and adaptive_policy.prefer_sssp_host(prepared):
        try:
            hit = _cpp_host_multi_source_dijkstra(
                prepared, G, sources=sources, weight=weight, target=None
            )
        except _DenseResultShapeError:
            raise
        except Exception:
            hit = None
        if hit is not None:
            return hit

    hit = _cpp_gpu_multi_source_dijkstra(
        prepared, G, sources=sources, weight=weight, target=None
    )
    if hit is None:
        raise RuntimeError(
            "sssp backend unavailable: cpp_dijkstra_multisource not found"
        )
    return hit


def _needs_exact_paths(prepared, G, weight):
    """Check integer path sums before the native graph rounds weights to FP64."""
    if weight is None or prepared.get("bulk_csr"):
        return False
    cached = prepared.get("path_precision")
    if cached is not None and cached[0] == weight:
        return cached[1]

    from numpy import generic

    # Ordinary unit and byte weights are safe for every native graph size.
    # Use the same native attribute check as the public path implementation.
    from easygraph.classes._native_graphs import _cpp
    from easygraph.classes.graph import _CacheAwareEdgeAttrDict

    adj = _adj_dict(G)
    scan = getattr(_cpp, "_graph_path_weight_flags", None)
    if scan is not None and type(weight) is str and type(adj) is dict:
        flags = scan(adj, weight, _CacheAwareEdgeAttrDict)
        if flags is not None and (flags[0] or flags[2]):
            if prepared.get("mutation_generation") is not None:
                prepared["path_precision"] = (weight, False)
                if flags[0]:
                    prepared["unit_weight"] = weight
            return False

    # A simple path uses each edge at most once and a cycle at most n edges.
    # All integral sums share the low zero bits common to the edge weights.
    order = None if prepared["directed"] else prepared.get("node_to_idx")
    bound = bits = largest = 0
    for u, row in adj.items():
        for v, data in row.items():
            cost = data.get(weight, 1)
            if type(cost) not in (int, float) and isinstance(cost, generic):
                cost = cost.item()
            if isinstance(cost, float):
                continue
            if not isinstance(cost, int):
                return True
            if order is not None and order[u] > order[v]:
                continue
            cost = abs(cost)
            bits |= cost
            bound += cost
            if cost > largest:
                largest = cost
    bound = min(bound, len(prepared["nodes"]) * largest)
    unsafe = bound > sys.float_info.max or bound > ((bits & -bits) << 53)
    if prepared.get("mutation_generation") is not None:
        prepared["path_precision"] = (weight, unsafe)
    return unsafe


def _path_prefix(adj, source, target, row, weight):
    from easygraph.gpu._path_output import settled_prefix

    if getattr(adj, "cflag", False) and not adj.is_directed():
        # GraphC inserts reverse entries while building public adjacency.
        # Reuse its native order without expanding all edge dictionaries.
        from easygraph.classes._native_graphs import _cpp

        if weight is None and hasattr(_cpp, "cpp_bfs_distances"):
            labels = _cpp.cpp_bfs_distances(adj, source, target)
            result = {source: row[source]}
            result.update((node, row[node]) for node in labels)
            return result
        if isinstance(weight, str) and hasattr(_cpp, "cpp_dijkstra_distances"):
            labels = _cpp.cpp_dijkstra_distances(adj, source, weight, target)
            return {node: row[node] for node in labels}
        adj = adj.adj

    def neighbors(u):
        if weight is None:
            for v in adj[u]:
                yield v, 1
        else:
            for v, data in adj[u].items():
                yield v, float(data.get(weight, 1))

    neighbors.unweighted = weight is None
    prefix = settled_prefix(source, target, lambda v: row.get(v, math.inf), neighbors)
    if target in row and target not in prefix:
        raise RuntimeError("CUDA distances disagree with the target path")
    return prefix


@_check_sources
def _path_rows(G, sources, weight, target, bellman):
    """Return mappings on every backend. Only valid labels reach the graph cache."""
    if not sources:
        return {}
    sources = list(dict.fromkeys(sources))
    name = "bellman_ford" if bellman else "sssp"
    # C++ graphs already own their adjacency. Do not expand it into Python
    # or cache results across in-place native edits without a generation.
    if getattr(G, "cflag", False):
        if not G.number_of_edges():
            return {s: {s: 0.0} for s in sources}
        index = G.node_index
        prepared = {"native_path": True, "nodes": index, "node_to_idx": index}
    else:
        prepared = _prepare_graph_cache(G)
        if _edge_slots(prepared) == 0:
            return {s: {s: 0.0} for s in sources}
        if prepared.get("bulk_csr") and getattr(G, "weight_key", "") is None:
            # The native unit-cost path takes no column, even for a named key.
            weight = None
        elif (
            not bellman
            and prepared.get("bulk_csr")
            and weight is not None
            and not _bulk_weight_available(G, weight)
        ):
            raise NotImplementedError(
                "weighted Dijkstra requires an EGGPU CSR artifact containing "
                f"the {weight!r} edge attribute"
            )
    host = cuda_devices_hidden()
    if not host:
        _require_native_cuda()
    exact = not prepared.get("native_path") and _needs_exact_paths(prepared, G, weight)
    if exact or (host and (bellman or prepared.get("bulk_csr"))):
        from easygraph.functions.path.path import _dijkstra_cpu
        from easygraph.functions.path.path import _single_source_bellman_ford_cpu

        if exact and not host:
            warnings.warn(
                "Path weights may lose precision in CUDA FP64. Using CPU arithmetic.",
                RuntimeWarning,
                stacklevel=2,
            )
        solve = _single_source_bellman_ford_cpu if bellman else _dijkstra_cpu
        return {s: solve(G, s, weight, target) for s in sources}
    if prepared.get("native_path"):
        rows, seconds = _solve_paths(prepared, G, sources, weight, bellman)
    else:
        key = _cache_key(name, bool(prepared["directed"]), tuple(sources), weight)
        hit = _result_cache_get(prepared, key)
        if hit is None:
            rows, seconds = _solve_paths(prepared, G, sources, weight, bellman)
            _result_cache_put(prepared, key, rows, seconds)
        else:
            rows, seconds = hit
    set_last_kernel_time(name, 0.0 if host else seconds)
    if weight == prepared.get("unit_weight"):
        weight = None
    if bellman and target is not None:
        return {
            source: ({target: row[target]} if target in row else row)
            for source, row in rows.items()
        }
    if bellman and weight is not None:
        return rows
    # Use the loaded snapshot even if the original CSR files have changed.
    adj = G if prepared.get("native_path") else G.adj
    if target is not None or not isinstance(rows, _DenseMultiSourceSSSPDict):
        return {
            source: _path_prefix(adj, source, target, rows[source], weight)
            for source in sources
        }
    if prepared.get("bulk_csr"):
        # Immutable CSR can defer ordering until the first iteration.
        rows._snapshot = (adj, weight)
    else:
        for source, row in rows.items():
            row._order(source, adj, weight)
    return rows


def multi_source_dijkstra(G, sources, weight="weight", target=None):
    set_last_kernel_time("sssp", 0.0)
    rows = _path_rows(G, sources, weight, target, False)
    set_last_kernel_time(
        "bfs" if weight is None else "dijkstra", get_last_kernel_time("sssp")
    )
    return rows


def single_source_dijkstra(G, source, weight="weight", target=None):
    rows = multi_source_dijkstra(G, [source], weight=weight, target=target)
    set_last_kernel_time("dijkstra", get_last_kernel_time("sssp"))
    # A rejected, unhashable source has no entry in the batch mapping.
    return rows[source] if rows else {}


def multi_source_bfs(G, sources, target=None):
    return multi_source_dijkstra(G, sources, weight=None, target=target)


def single_source_bfs(G, source, target=None):
    rows = multi_source_bfs(G, [source], target=target)
    return rows[source] if rows else {}


def multi_source_bellman_ford(G, sources, weight="weight", target=None):
    set_last_kernel_time("bellman_ford", 0.0)
    return _path_rows(G, sources, weight, target, True)


def single_source_bellman_ford(G, source, weight="weight", target=None):
    rows = multi_source_bellman_ford(G, [source], weight=weight, target=target)
    return rows[source] if rows else {}


def k_core(G):
    prepared = _graph_context(G)
    # Native core numbers count both incidences of every directed arc.
    # No logical-undirected artifact is needed, including for bulk CSR.
    cache_key = _cache_key("kcore", bool(prepared["directed"]))
    cached = _result_cache_get(prepared, cache_key)
    if cached is not None:
        values, kernel_s = cached
        set_last_kernel_time("kcore", kernel_s)
        return values

    if adaptive_policy.prefer_kcore_host(prepared):
        try:
            host_hit = _cpp_host_k_core(prepared, G)
        except _DenseResultShapeError:
            raise
        except Exception:
            host_hit = None
        if host_hit is not None:
            values, kernel_s = host_hit
            set_last_kernel_time("kcore", kernel_s)
            _result_cache_put(prepared, cache_key, values, kernel_s)
            return values

    cpp_hit = _cpp_gpu_k_core(prepared, G)
    if cpp_hit is None:
        raise RuntimeError("k-core backend unavailable: cpp_k_core not found")
    values, kernel_s = cpp_hit
    set_last_kernel_time("kcore", kernel_s)
    _result_cache_put(prepared, cache_key, values, kernel_s)
    return values


def betweenness_centrality(
    G,
    weight=None,
    sources=None,
    normalized=True,
    endpoints=False,
):
    prepared = _graph_context(G)
    source_tuple = None if sources is None else tuple(sources)
    cache_key = _cache_key(
        "bc",
        bool(prepared["directed"]),
        str(weight),
        source_tuple,
        bool(normalized),
        bool(endpoints),
    )
    cached = _result_cache_get(prepared, cache_key)
    if cached is not None:
        values, kernel_s = cached
        set_last_kernel_time("bc", kernel_s)
        return values

    cpp_hit = _cpp_gpu_betweenness(
        prepared,
        G,
        weight=weight,
        sources=sources,
        normalized=normalized,
        endpoints=endpoints,
    )
    if cpp_hit is None:
        raise RuntimeError(
            "bc backend unavailable: cpp_betweenness_centrality not found"
        )
    values, kernel_s = cpp_hit
    set_last_kernel_time("bc", kernel_s)
    _result_cache_put(prepared, cache_key, values, kernel_s)
    return values


def closeness_centrality(G, weight=None, sources=None):
    prepared = _graph_context(G)
    source_key = None if sources is None else tuple(sources)
    source_arg = None if source_key is None else source_key
    cache_key = _cache_key(
        "closeness",
        bool(prepared["directed"]),
        str(weight),
        source_key,
    )
    cached = _result_cache_get(prepared, cache_key)
    if cached is not None:
        values, kernel_s = cached
        set_last_kernel_time("closeness", kernel_s)
        return values

    nodes = prepared.get("nodes", [])
    if not nodes or (source_key is not None and not source_key):
        set_last_kernel_time("closeness", 0.0)
        return []
    cpp_hit = _cpp_gpu_closeness(prepared, G, weight=weight, sources=source_arg)
    if cpp_hit is None:
        raise RuntimeError(
            "closeness backend unavailable: cpp_closeness_centrality not found"
        )
    values, kernel_s = cpp_hit
    set_last_kernel_time("closeness", kernel_s)
    _result_cache_put(prepared, cache_key, values, kernel_s)
    return values


def _structural_metric(G, metric, nodes, weight):
    prepared = _graph_context(G)
    cpp_hit = _cpp_gpu_structural_dense(prepared, G, metric, nodes, weight)
    if cpp_hit is None:
        raise RuntimeError(
            f"{metric} backend unavailable: cpp_gpu_{metric}_dense not found"
        )
    values, kernel_s = cpp_hit
    set_last_kernel_time(metric, kernel_s)
    return values


def effective_size(G, nodes=None, weight=None):
    return _structural_metric(G, "effective_size", nodes, weight)


def constraint(G, nodes=None, weight=None):
    return _structural_metric(G, "constraint", nodes, weight)


def hierarchy(G, nodes=None, weight=None):
    return _structural_metric(G, "hierarchy", nodes, weight)


def efficiency(G, nodes=None, weight=None):
    import numpy as np

    e_size = effective_size(G, nodes=nodes, weight=weight)
    kernel_s = get_last_kernel_time("effective_size")
    degree = np.asarray(
        _weighted_degree_values(G, e_size._nodes, weight), dtype=np.float64
    )
    out = np.full(len(e_size), np.nan, dtype=np.float64)
    np.divide(e_size.values(), degree, out=out, where=degree != 0)
    set_last_kernel_time("efficiency", kernel_s)
    return _DenseValueDict(e_size._nodes, out, node_to_idx=e_size._node_to_idx)
