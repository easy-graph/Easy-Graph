"""Synchronous multi-device graph metrics on versioned EasyGraph views."""

from contextlib import contextmanager
from functools import lru_cache

import numpy as np

from ._cooperative_cuda import UnsupportedInput
from ._cooperative_cuda import gather_rows
from ._cooperative_cuda import host_parts as _gather
from ._cooperative_cuda import split_rows as _parts
from ._operations import EGO_NAMES
from ._operations import bit_parallel_closeness
from ._operations import centrality_threads
from ._operations import centrality_workspace
from ._operations import ego_names
from ._operations import share_source as _share_source
from ._prepared_graph import result_list
from ._prepared_graph import result_mapping


def _host(graph, name, build):
    cache = getattr(graph, "host_cache", None)
    return build() if cache is None else cache(name, build)


@lru_cache(maxsize=None)
def _kernel(name):
    from pathlib import Path

    import cupy as cp

    from ._cooperative_cuda import centrality_source

    frontier = (
        Path(__file__).with_name("_centrality_frontier.cuh").read_text(encoding="utf-8")
    )
    return cp.RawKernel(centrality_source() + frontier + _CUDA, name)


def _run_rows(kernel, n, args):
    if n:
        _kernel(kernel)(((n + 127) // 128,), (128,), args)


def _transition(graph, weight, lazy):
    n = graph.n

    def transition():
        out, dest, weights = graph.csr(weight)
        if (
            not lazy
            and weight is None
            and n >= (16384 if graph.compact else 65536)
            and max(n, len(dest)) < 1 << 31
            and (graph.compact or not graph.directed)
        ):
            # Defer the reverse layout to each GPU. In particular, do not
            # materialize a second billion-edge array in host memory.
            # Keep only a boolean dangling flag for each row on the host.
            # Resident solvers derive FP64 reciprocals on each GPU from the
            # outgoing offsets used for the transpose. No host FP64 copy.
            return None, dest, None, np.equal(out[:-1], out[1:])
        if (
            not lazy
            and weight is not None
            and graph.compact
            and weights.dtype == np.uint8
            and 65536 <= n < 1 << 31
            and 0 < len(dest) < 1 << 31
        ):
            # Full row strengths and sink flags are built on the device.
            # Never expand a byte column to one host double per arc.
            return None, dest, weights, None
        incoming, sources, weights_in = graph.csr(weight, reverse=True)
        if weight is None:
            degree = np.diff(out).astype(np.float64)
            dangling = degree == 0
            degree[dangling] = 1.0
            # One reciprocal per source vertex, not one FP64 value per arc.
            np.reciprocal(degree, out=degree)
            return incoming, sources, degree, dangling
        if not graph.compact and (
            not np.isfinite(weights).all() or (weights < 0).any()
        ):
            raise UnsupportedInput(
                "PageRank needs finite, nonnegative GPU edge weights"
            )
        starts = out[:-1]
        nonempty = starts < out[1:]
        sums = np.zeros(n)
        with np.errstate(over="ignore"):
            sums[nonempty] = np.add.reduceat(
                weights, starts[nonempty], dtype=np.float64
            )
        dangling = sums == 0
        sums[dangling] = 1.0
        overflow = np.flatnonzero(np.isposinf(sums))
        if overflow.size:
            # A finite row can overflow its sum. Scaling that row leaves all
            # transition probabilities unchanged.
            scales = np.ones(n)
            for i in overflow:
                row = weights[out[i] : out[i + 1]]
                scales[i] = row.max()
                sums[i] = np.sum(row / scales[i])
            probabilities = scales[sources]
            np.divide(weights_in, probabilities, out=probabilities)
            probabilities /= sums[sources]
        else:
            # Direct division also handles a subnormal denominator whose
            # reciprocal alone would overflow.
            probabilities = sums[sources]
            np.divide(weights_in, probabilities, out=probabilities)
        return incoming, sources, probabilities, dangling

    return _host(graph, ("pr", weight, lazy), transition)


def _pagerank(graph, devices, weight=None, alpha=0.85, tol=None, max_iter=None):
    from easygraph.analysis import _iteration_policy

    n = graph.n
    limit, tol, lazy = _iteration_policy(n, alpha, max_iter, tol)
    if not n:
        return {}

    from ._cooperative_rank import distributed_ranks

    transition_view = _transition(graph, weight, lazy)
    ranks = distributed_ranks(
        graph, devices, transition_view, weight, alpha, tol, limit, lazy=lazy
    )
    if not getattr(graph, "rank_normalized", False):
        norm = ranks.sum()
        if norm <= 0.0:
            ranks.fill(1.0 / n)
        else:
            ranks /= norm
    return (
        ranks
        if getattr(graph, "array_output", False)
        else result_mapping(graph.labels, ranks)
    )


def _binary_ties(offsets, indices, costs=None):
    """Project directed CSR with implicit unit or explicit byte costs.

    A directed int32 input can expand past 2**31 entries. Keep vertex
    identifiers narrow even when an absolute position needs 64 bits.
    """
    from ._prepared_graph import _native

    native = _native()
    if costs is None:
        build = getattr(native, "_graph_binary_ties", None)
        args = (offsets, indices)
    else:
        build = getattr(native, "_graph_byte_ties", None)
        args = (offsets, indices, costs)
    if build is not None:
        row, col, ties, total, peak = build(*args)
    else:
        from scipy.sparse import csr_matrix

        n = len(offsets) - 1
        # Widen before the two directions are added. A pair can sum to 510.
        data = (
            np.broadcast_to(np.uint8(1), indices.shape)
            if costs is None
            else costs.astype(np.uint16)
        )
        graph = csr_matrix((data, indices, offsets), shape=(n, n))
        if graph.diagonal().any():
            raise UnsupportedInput(
                "Self-loop structural-hole queries use the public reference"
            )
        symmetric = (graph + graph.T).tocsr()
        symmetric.sort_indices()
        row, col, ties = symmetric.indptr, symmetric.indices, symmetric.data
        active = row[:-1] != row[1:]
        starts = row[:-1][active]
        total = np.zeros(n)
        peak = np.zeros(n)
        total[active] = np.add.reduceat(ties, starts, dtype=np.float64)
        peak[active] = np.maximum.reduceat(ties, starts)
    dtype = np.int32 if len(col) < 1 << 31 else np.int64
    return (
        row.astype(dtype, copy=False),
        col.astype(np.int32, copy=False),
        ties,
        total,
        peak,
    )


def _mutual_view(graph, weight):
    compact = getattr(graph, "compact", False)
    if not compact and getattr(graph, "original", None) is not None:
        from easygraph.functions.structural_holes._rows import mutual_view

        cached = mutual_view(
            graph.original, weight, labels=graph.labels, index=graph.index
        )
        if cached is not None:
            return cached[-1].columns()
    offset, indices, values = graph.csr(weight)
    if compact:
        binary = weight is None or graph.original._weight is None
        byte_costs = not binary and values.dtype == np.uint8
        bounds = getattr(graph.original, "_range", None)
        if (
            byte_costs
            and values.size
            and (bounds is None or bounds[0] == 0)
            and values.min() == 0
        ):
            raise UnsupportedInput(
                "Zero-strength structural-hole queries use the public reference"
            )
        if (binary or byte_costs) and graph.directed:
            # The native merge already checks loops in its first pass.
            # Inspect the diagonal separately only on invalid input.
            try:
                if binary:
                    return _binary_ties(offset, indices)
                return _binary_ties(offset, indices, values)
            except ValueError:
                if not graph.original._loop_count:
                    raise
        has_loops = graph.original._loop_count
        if binary and not has_loops:
            return offset, indices, None, None, None
        if byte_costs and not has_loops:
            # For symmetric rows, the common factor two cancels.
            return _symmetric_ties(offset, indices, values.astype(np.uint16))
        values = np.asarray(values, dtype=np.float64)
    else:
        u, v, _ = graph.edges(weight)
        has_loops = (u == v).any()
    if has_loops:
        raise UnsupportedInput(
            "Self-loop structural-hole queries use the public reference"
        )
    if weight is not None:
        if not np.isfinite(values).all() or (values < 0).any():
            raise UnsupportedInput(
                "Structural-hole GPU weights must be finite and nonnegative"
            )
        if (values == 0.0).any():
            raise UnsupportedInput(
                "Zero-strength structural-hole queries use the public reference"
            )
    # For symmetric rows the factor two cancels. Unit rows need no strength
    # arrays at all. Directed rows must keep the relative contribution of
    # reciprocal ties even in the unweighted case.
    if graph.directed:
        from scipy.sparse import csr_matrix

        weighted = csr_matrix((values, indices, offset), shape=(graph.n, graph.n))
        mutual = (weighted + weighted.T).tocsr()
        mutual.sort_indices()
        offset, indices, values = mutual.indptr, mutual.indices, mutual.data
    small = max(graph.n, len(indices)) < np.iinfo(np.int32).max
    dtype = np.int32 if small else np.int64
    structure = offset.astype(dtype, copy=False), indices.astype(dtype, copy=False)
    if not graph.directed and weight is None:
        return (*structure, None, None, None)
    return _symmetric_ties(*structure, values)


def _symmetric_ties(offset, indices, values):
    nonempty = offset[1:] != offset[:-1]
    strengths = np.zeros(len(offset) - 1)
    maxima = np.zeros_like(strengths)
    starts = offset[:-1][nonempty]
    strengths[nonempty] = np.add.reduceat(values, starts, dtype=np.float64)
    maxima[nonempty] = np.maximum.reduceat(values, starts)
    if not np.isfinite(strengths).all():
        raise UnsupportedInput("Non-finite totals require the public reference")
    return offset, indices, values, strengths, maxima


_SLICE_MIN = 1 << 15


def _slice_columns(graph, weight, ids, devices=()):
    """Shrink outgoing CSR before projection without renormalizing the slice."""
    from ._prepared_graph import _native

    original = graph.original
    costs = None if weight is None else original._weight
    if costs is not None and costs.dtype != np.uint8:
        return None
    result = ...
    build = None
    if devices and graph.directed:
        from . import _selected_cuda

        # A scan of a small adjacency on the host costs less than loading
        # the extraction kernels for the first time. Once those kernels
        # are present we can borrow resident columns even for small graphs.
        small = graph.n < (1 << 20) and len(original._col) < (1 << 20)
        if small and not _selected_cuda.kernels_loaded():
            build = getattr(_native(), "_graph_selected_ties", None)
        if build is None:
            result = _selected_cuda.resident(graph, devices, weight, ids)
    if result is ...:
        build = build or getattr(_native(), "_graph_selected_ties", None)
        if build is None:
            return None
        row, col, _ = graph.csr(weight)
        result = build(row, col, costs, ids, graph.directed, graph.n // 8)
    if result is None:
        return None
    ptr, index, values, strength, peak, local = result
    if costs is None:
        if graph.directed:
            ptr, index, ties, _, _ = _binary_ties(ptr, index)
        else:
            ties = np.ones(len(index), dtype=np.uint8)
    elif graph.directed:
        ptr, index, ties, _, _ = _binary_ties(ptr, index, values)
    else:
        ties = values.astype(np.uint16)
    return (ptr, index, ties, strength, peak), local


def _selected_ties(graph, weight, ids, devices=()):
    if (
        ids is None
        or not getattr(graph, "compact", False)
        or graph.n < _SLICE_MIN
        or len(ids) > min(4096, graph.n // 64)
        or (
            not getattr(graph, "requires_neighborhood", False)
            and (weight, ("mutual", weight)) in getattr(graph, "_host", {})
        )
    ):
        return None
    if devices and not getattr(graph, "requires_neighborhood", False):
        missing = getattr(getattr(graph, "storage", None), "missing", None)
        if missing and not missing(graph.key, weight, devices, ("mutual", weight)):
            return None
    # At most one host slice per weight column. Device entries compete for
    # the same bounded cache as full views. Never key by array address.
    import hashlib

    record = _host(graph, ("ego_selected", weight), dict)
    # Share the induced graph across permutations and repeated centers.
    # Only the local ID array follows the requested order. Rebuild the
    # tile boundaries on each call because they index this request.
    unique, inverse = np.unique(ids, return_inverse=True)
    token = hashlib.sha256(unique).digest()
    if record.get("token") != token:
        record.clear()
        record.update(token=token, data=_slice_columns(graph, weight, unique, devices))
    elif record["data"] is not None:
        graph.solver = "ego_cached_slice"
    if record["data"] is not None:
        host, local = record["data"]
        return host, local[inverse], ("ego_selected", weight, token)
    return None


def _tile_rows(offsets, ids=None):
    """Map every group of 32 alters to its center, only for skewed requests."""
    if len(offsets) - 1 >= 1 << 31:
        return None
    if ids is None:
        if len(offsets) <= 128:
            return None
        degree = np.diff(offsets)
    else:
        degree = offsets[ids + 1] - offsets[ids]
    if degree.max(initial=0) <= 128:
        return None
    # Absolute positions in a symmetric projection can be wide. Tile
    # numbers and center IDs can remain int32 in the same launch.
    groups = degree // 32 + (degree % 32 != 0)
    if offsets.dtype != np.int32 and groups.sum(dtype=np.int64) >= 1 << 31:
        return None
    ptr = np.empty(len(degree) + 1, dtype=np.int32)
    ptr[0] = 0
    np.cumsum(groups, out=ptr[1:])
    centers = np.repeat(np.arange(len(degree), dtype=np.int32), groups)
    # The binary skip on skewed intersections limits the work at a hub.
    # Keep output intervals contiguous for device-to-host collection.
    cost = np.maximum(1, degree.astype(np.int64)) * np.minimum(
        128, degree + np.int64(1)
    )
    boundary = np.empty(len(degree) + 1, dtype=np.int64)
    boundary[0] = 0
    np.cumsum(cost, out=boundary[1:])
    return ptr, centers, boundary


@lru_cache(maxsize=12)
def _ego_kernel(narrow, unit, tiled, binary=False, short=False):
    from pathlib import Path

    import cupy as cp

    source = Path(__file__).with_name("_ego.cuh").read_text(encoding="utf-8")

    opts = (
        f"-DEGO_INT32={int(narrow)}",
        f"-DEGO_UNIT={int(unit)}",
        f"-DEGO_BINARY={int(binary)}",
        f"-DEGO_SHORT={int(short)}",
        f"-DEGO_TILED={int(tiled)}",
    )
    return (
        cp.RawKernel(source, "ego", options=opts),
        cp.RawKernel(source, "collect", options=opts) if tiled else None,
        cp.RawKernel(source, "ego_index", options=opts) if tiled and unit else None,
    )


def _unit_ego_index(cp, graph, d, data, offsets, kernel):
    """Share degree reciprocals and a bounded index between unit-tie queries."""
    n = len(offsets) - 1
    empty = (np.uint64(0),) * 3
    if n > 1 << 18 or offsets[-1] > 1 << 21:
        return empty

    def build():
        threshold = 256
        hubs = _host(
            graph,
            ("ego_hubs",),
            lambda: int(np.count_nonzero(np.diff(offsets) >= threshold)),
        )
        words = hubs * ((n + 31) // 32)
        place = bits = np.uint64(0)
        inverse = cp.empty(n, dtype=cp.float64)
        if 0 < words <= (8 << 20) // 4:
            place = cp.zeros(n + 1, dtype=cp.int32)
            bits = cp.zeros(words, dtype=cp.uint32)
        kernel(
            ((n + 3) // 4,),
            (128,),
            (
                data[0],
                data[1],
                np.int32(n),
                np.int32(threshold),
                place,
                bits,
                np.int32(hubs),
                inverse,
            ),
        )
        return place, bits, inverse

    try:
        return graph.device_cache(d, ("ego_unit_index",), build, dependency=None)
    except cp.cuda.memory.OutOfMemoryError:
        return empty


@contextmanager
def _borrow_native(symbol, devices):
    """Borrow only a managed Session and keep its workers alive until return."""
    from . import _bridge

    if _bridge._native_runtime_owner is None:
        yield None
        return
    # Session creation, query and close use this same reentrant lock. Recheck
    # ownership under it; an ordinary call never starts/reconfigures workers.
    with _bridge._native_runtime_lock:
        owner = _bridge._native_runtime_owner
        if owner is None or owner.closed or not set(devices).issubset(owner.devices):
            yield None
            return
        fn = getattr(owner.cpp, symbol, None)
        yield (owner.cpp, fn) if fn is not None else None


def _native_ego(op, graph, devices, selected, ids):
    with _borrow_native("cpp_egmgpu_replicated_" + op, devices) as native_api:
        if native_api is None:
            return None
        cpp, fn = native_api
        offsets, indices, _ = graph.csr()
        if max(graph.n, len(indices)) > np.iinfo(np.int32).max:
            return None

        def build():
            u, v, _ = graph.edges()
            if (u == v).any():
                raise UnsupportedInput(
                    "Self-loop structural-hole queries use the public reference"
                )
            # The native kernel uses a sorted logical-undirected projection and
            # retains the original arcs for reciprocal weights. Build it only once.
            mutual_off, mutual_col, _ = graph.csr(undirected=True)
            degree = np.diff(mutual_off).astype(np.int32)
            row = np.repeat(np.arange(graph.n, dtype=np.int32), degree)
            lower = row < mutual_col
            u, v = row[lower], mutual_col[lower]
            flip = degree[u] > degree[v]
            layers = (
                ("lower", u, v),
                ("upper", v, u),
                ("forward", np.where(flip, v, u), np.where(flip, u, v)),
            )
            projection = {"degree": degree, "unique_edge_count": len(u)}
            for name, src, dst in layers:
                order = np.lexsort((dst, src))
                projection[name + "_V"] = np.r_[
                    0, np.cumsum(np.bincount(src, minlength=graph.n))
                ].astype(np.int32)
                projection[name + "_E"] = dst[order].astype(np.int32)
            return cpp.cpp_graph_from_csr_arrays(
                offsets.astype(np.int32),
                indices.astype(np.int32),
                directed=True,
                undirected_projection=projection,
            )

        native = _host(graph, ("native-ego",), build)
        data = fn(
            native,
            devices=list(devices),
            nodes=ids.tolist() if ids is not None else list(range(graph.n)),
            return_diagnostics=True,
            output_format="dense",
        )
        values = np.asarray(data["values_dense"], dtype=float)
        if ids is not None and len(values) != len(ids):
            # The replicated kernel computes each vertex once. GraphC arrays
            # retain the caller's order, including repeated positions.
            by_id = dict(zip(data["nodes_dense"], values))
            values = np.fromiter((by_id[i] for i in ids), dtype=float, count=len(ids))
        if hasattr(graph, "rank_stats"):
            graph.rank_stats["devices"] = tuple(data["devices_used"])
        if not graph.directed and op == "efficiency":
            # Two opposite arcs in the native encoding give each edge twice its
            # original contribution to the unweighted degree.
            values *= 2.0
        return (
            values
            if getattr(graph, "array_output", False)
            else result_mapping(selected, values)
        )


def _row_devices(graph, devices, count):
    """Only workers owning output rows need a projection or a source queue."""
    if count < len(devices):
        # A device result still needs one owner for an empty selection.
        used = count or int(getattr(graph, "device_output", False))
        devices = devices[:used]
        # The dispatcher merges per-request statistics into last_execution.
        if hasattr(graph, "rank_stats"):
            graph.rank_stats["devices"] = tuple(devices)
    return devices


def _ego(op, graph, devices, nodes=None, weight=None, metrics=None):
    import cupy as cp

    if nodes is None:
        selected = graph.labels
    elif getattr(graph, "native", False) and graph.array_output:
        # The dense native API returns one value for every requested position.
        selected = tuple(nodes)
    else:
        selected = tuple(dict.fromkeys(nodes))
    ids = (
        None
        if nodes is None
        else np.fromiter(
            (graph.index[x] for x in selected), dtype=np.int64, count=len(selected)
        )
    )
    fused = op == "ego_metrics"
    fields = ego_names(metrics) if fused else (op,)
    array = getattr(graph, "array_output", False)
    devices = _row_devices(graph, devices, len(selected))
    if not selected:
        if array:
            return np.empty((len(fields), 0) if fused else (0,), dtype=np.float64)
        return {name: {} for name in fields} if fused else {}
    if weight is None and not fused and not getattr(graph, "compact", False):
        result = _native_ego(op, graph, devices, selected, ids)
        if result is not None:
            return result
    view_key = ("mutual", weight)
    local = _selected_ties(graph, weight, ids, devices)
    resident = {}
    if local is None:
        if getattr(graph, "requires_neighborhood", False):
            raise UnsupportedInput(
                "Selected neighborhood unavailable or exceeds the upload limit"
            )
        if (
            getattr(graph, "compact", False)
            and graph.directed
            and (weight, view_key) not in getattr(graph, "_host", {})
        ):
            from . import _mutual_cuda

            resident = _mutual_cuda.resident(graph, weight, devices, view_key)
        if len(resident) == len(devices):
            # The row boundaries alone support work balancing. Positive edits
            # change tie strengths, never these offsets.
            first = resident[devices[0]]
            with cp.cuda.Device(devices[0]):
                ptr = graph.host_cache(
                    "ego.offsets", lambda: first[0].get(), dependency=None
                )
            host = (ptr, None, first[2])
            graph.solver = "ego_device"
        else:
            host = _host(graph, view_key, lambda: _mutual_view(graph, weight))
    else:
        host, ids, view_key = local
        if getattr(graph, "solver", None) not in (
            "ego_resident_slice",
            "ego_staged_slice",
            "ego_cached_slice",
        ):
            graph.solver = "ego_neighborhood"
    if ids is None:
        tiles = _host(graph, ("ego_tiles",), lambda: _tile_rows(host[0]))
    else:
        tiles = _tile_rows(host[0], ids) if len(ids) <= 4096 else None
    kernel, collect, index_kernel = _ego_kernel(
        host[0].dtype == np.int32,
        host[2] is None,
        tiles is not None,
        host[2] is not None and host[2].dtype == np.uint8,
        host[2] is not None and host[2].dtype == np.uint16,
    )
    slots = np.int32(
        sum((i + 1) << (4 * EGO_NAMES.index(key)) for i, key in enumerate(fields))
    )
    pieces = []
    rates = getattr(graph, "rates", None)
    if rates is not None:
        rates = rates[: len(devices)]
    if tiles is None or len(devices) == 1:
        shards = _parts(len(selected), devices, rates)
    else:
        from ._cooperative_topology import _balanced_centres

        shards = _balanced_centres(tiles[-1], devices, rates)
    for d, lo, hi in shards:
        with cp.cuda.Device(d):
            data = (
                resident[d]
                if d in resident
                else graph.device_cache(
                    d,
                    view_key,
                    lambda: tuple(
                        np.uint64(0) if x is None else cp.asarray(x) for x in host
                    ),
                )
            )
            output = cp.empty(
                (len(fields), hi - lo) if fused else hi - lo, dtype=np.float64
            )
            start = np.int64(lo)
            count = np.int64(hi - lo)
            if tiles is None:
                selected_ids = np.uint64(0) if ids is None else cp.asarray(ids[lo:hi])
                kernel(
                    ((hi - lo + 3) // 4,),
                    (128,),
                    (*data, selected_ids, start, output, count, slots),
                )
            else:
                first = np.int64(tiles[0][lo])
                groups = np.int64(tiles[0][hi]) - first
                if ids is None:
                    selected_ids = np.uint64(0)
                    ptr, centers = graph.device_cache(
                        d,
                        ("ego_tiles",),
                        lambda: (cp.asarray(tiles[0]), cp.asarray(tiles[1])),
                    )
                else:
                    # Tile numbering refers to positions in the request.
                    # Both kernels address the same complete selection.
                    selected_ids = cp.asarray(ids)
                    ptr, centers = cp.asarray(tiles[0]), cp.asarray(tiles[1])
                planes = (
                    3 if "hierarchy" in fields else 2 if "constraint" in fields else 1
                )
                partial = cp.empty(planes * int(groups), dtype=np.float64)
                index = ()
                if index_kernel is not None:
                    index = (np.uint64(0),) * 3
                    if ids is None and planes > 1:
                        index = _unit_ego_index(
                            cp, graph, d, data, host[0], index_kernel
                        )
                if groups:
                    kernel(
                        ((int(groups) + 3) // 4,),
                        (128,),
                        (
                            *data,
                            selected_ids,
                            start,
                            partial,
                            groups,
                            slots,
                            ptr,
                            centers,
                            first,
                            *index,
                        ),
                    )
                collect(
                    ((hi - lo + 127) // 128,),
                    (128,),
                    (
                        data[0],
                        data[3],
                        selected_ids,
                        ptr,
                        first,
                        groups,
                        start,
                        partial,
                        output,
                        count,
                        slots,
                    ),
                )
            pieces.append((d, output))
    if getattr(graph, "device_output", False):
        from ._device_output import rows

        return rows(pieces)
    if fused:
        shards = _gather(pieces)
        values = shards[0] if len(shards) == 1 else np.concatenate(shards, axis=-1)
        if array:
            return values
        return {
            name: result_mapping(selected, row) for name, row in zip(fields, values)
        }
    result = gather_rows(pieces)
    return result if array else result_mapping(selected, result)


def ego_metrics(graph, devices, nodes=None, weight=None):
    """Compute four structural-hole metrics in one traversal of each ego network."""
    return _ego("ego_metrics", graph, devices, nodes=nodes, weight=weight)


def _native_centrality(op, graph, devices, sources, weight, normalized, endpoints):
    """Use the existing source-sharded CUDA implementation when it is installed."""
    if getattr(graph, "compact", False):
        return None
    symbol = "cpp_egmgpu_replicated_" + ("betweenness" if op == "bc" else op)
    with _borrow_native(symbol, devices) as native_api:
        if native_api is None:
            return None
        cpp, fn = native_api
        offsets, indices, values = graph.csr(weight)
        if max(graph.n, indices.size) > np.iinfo(np.int32).max:
            return None
        # The immutable bulk importer admits simple, sorted CSR without self-loops.
        u, v, _ = graph.edges(weight)
        if graph.host_cache(
            "centrality.loops", lambda: bool((u == v).any()), dependency=None
        ):
            return None

        def bulk():
            return cpp.cpp_graph_from_csr_arrays(
                offsets.astype(np.int32),
                indices.astype(np.int32),
                directed=graph.directed,
                weights=None if weight is None else values,
                weight_key=weight or "weight",
            )

        native = _host(graph, ("native-centrality", weight), bulk)
        args = dict(sources=sources, weight=weight, devices=list(devices))
        if op == "bc":
            args.update(normalized=normalized, endpoints=endpoints)
        data = fn(native, **args)
        result = np.asarray(data["values_dense"], dtype=np.float64)
        return (
            result.copy()
            if getattr(graph, "array_output", False)
            else result_list(result)
        )


def _centrality_profile(graph, arcs):
    """Reuse the placement probe and skip it on unambiguous shapes."""
    if graph.n < 1024 or (arcs > 5 * graph.n and graph.n < 32768 and arcs < (1 << 15)):
        return None
    from ._planner import _profile

    profile = graph.profile
    if profile is None:
        profile = graph.host_cache(
            "centrality.profile",
            lambda: _profile(graph.original, prepared=graph),
            dependency=None,
        )
    return profile


def _range_error(message):
    from ._cooperative import current

    policy = current()
    if policy is not None and policy.requested is None and policy.count is None:
        raise UnsupportedInput(message)
    raise OverflowError(message)


def _distance_scale(n, low, high, bc, *, paired=True):
    import math

    if not (low > 0.0 and np.isfinite(high)):
        raise UnsupportedInput(
            "Weighted GPU centrality requires positive finite distances"
        )
    # A shortest path has fewer than n edges. Only closeness also needs
    # the sum of the row. Keep as many exponent bits as possible.
    limit = np.finfo(float).max / n
    if not bc or paired:
        limit /= n
    if n <= 2 or high <= limit:
        return 1.0
    scale = 2.0 ** (math.frexp(limit / high)[1] - 1)
    if low < np.finfo(float).tiny / scale:
        _range_error("GPU centrality cannot safely scale this weight range")
    return scale


@lru_cache(maxsize=2)
def _check_increments(wide):
    """Check only the requested, reachable shortest paths in a risky column."""
    import cupy as cp

    index = "long long" if wide else "int"
    return cp.RawKernel(
        f"using Index = {index};\n"
        + r"""
        extern "C" __global__ void check_increments(
            const Index* ptr, const Index* col, const double* cost,
            const double* dist, long long n, int* lost) {
            dist += blockIdx.y*n;
            int lane = threadIdx.x & 31;
            for (long long v = ((long long)blockIdx.x*blockDim.x + threadIdx.x) / 32;
                 v < n; v += (long long)gridDim.x * blockDim.x / 32) {
                double d = dist[v];
                if (!(d > 0.) || !isfinite(d)) continue;
                for (long long j = (long long)ptr[v]+lane; j < ptr[v+1]; j+=32) {
                    double w = cost[j], next = dist[col[j]];
                    if ((next == d || next == w) && d + w == next) {
                        atomicExch(lost, 1);
                        return;
                    }
                }
            }
        }
        """,
        "check_increments",
    )


class _WideDistances:
    """CuPy-only request. The borrowed native solver may run wide rows on CPU."""

    def __init__(self, graph, scale, check):
        self._request = graph
        self.distance_scale = scale
        self._reports = {} if check else None

    def __getattr__(self, name):
        return getattr(self._request, name)

    @property
    def check_steps(self):
        return self._check if self._reports is not None else None

    def _check(self, device, ptr, col, costs, distances, count):
        import cupy as cp

        if costs.dtype != np.float64 or distances.dtype != np.float64:
            _range_error(
                "GPU betweenness requires double precision for this weight range"
            )
        if device not in self._reports:
            self._reports[device] = cp.zeros(1, dtype=cp.int32)
        _check_increments(ptr.itemsize == 8)(
            (min(4096, (self.n + 3) // 4), count),
            (128,),
            (ptr, col, costs, distances, np.int64(self.n), self._reports[device]),
        )

    def verify(self):
        # One flag per GPU for the entire request, never a host row per source.
        import cupy as cp

        lost = 0
        for device, report in self._reports.items():
            with cp.cuda.Device(device):
                lost |= int(report.get()[0])
        if lost:
            _range_error("GPU betweenness cannot distinguish a positive path increment")


def _restore_closeness(values, scale):
    if isinstance(values, list):
        return [x * scale for x in values]
    if isinstance(values, np.ndarray):
        with np.errstate(under="ignore"):
            values *= scale
    else:
        import cupy as cp

        with cp.cuda.Device(values.device.id):
            values *= scale
            cp.cuda.get_current_stream().synchronize()
    return values


def _centrality(
    op, graph, devices, weight=None, sources=None, normalized=True, endpoints=False
):
    n = graph.n
    index = graph.index
    chosen = None if sources is None else [index[s] for s in sources]
    num_sources = n if chosen is None else len(chosen)
    devices = _row_devices(graph, devices, num_sources)
    if not num_sources:
        size = n if op == "bc" else 0
        if getattr(graph, "device_output", False):
            import cupy as cp

            with cp.cuda.Device(devices[0]):
                return cp.zeros(size, dtype=cp.float64)
        return np.zeros(size) if getattr(graph, "array_output", False) else [0.0] * size
    companion = None
    if op == "bc":
        from ._centrality_pair import receive

        companion = receive(graph.original)
    scale = 1.0
    columns = graph.csr(weight) if weight is not None else None
    if columns is not None and len(columns[2]):
        offsets, indices, weights = columns

        def bounds():
            if graph.compact and graph.original._range and graph.original._range[0] > 0:
                return graph.original._range
            return float(weights.min()), float(weights.max())

        low, high = _host(graph, ("centrality.bounds", weight), bounds)
        scale = _distance_scale(n, low, high, op == "bc", paired=companion is not None)
        if low == high == 1.0:
            weight = None
        else:
            # Match scan_costs in centrality.cpp (n+1 offsets, EG_DOUBLE_INF).
            # Keep wide columns on the path that validates reachable increments.
            small = low <= np.finfo(float).eps * (n + 1) * high
            if small or high >= 1e100 / (n + 1) or scale != 1.0:
                graph = _WideDistances(graph, scale, small and op == "bc")
    scores = _centrality_rows(
        op, graph, devices, weight, chosen, normalized, endpoints, companion
    )
    if scale != 1.0:
        if op == "closeness":
            return _restore_closeness(scores, scale)
        if companion:
            companion[0] = _restore_closeness(companion[0], scale)
    return scores


def _centrality_rows(
    op, graph, devices, weight, chosen, normalized, endpoints, companion
):
    import cupy as cp

    # A caller-owned native session must keep its worker lease from
    # submission through result collection, including unit-cost sources.
    if not getattr(graph, "compact", False) and not isinstance(graph, _WideDistances):
        native = _native_centrality(
            op, graph, devices, chosen, weight, normalized, endpoints
        )
        if native is not None:
            return native

    # For few sources, several blocks can cooperate on each one. Large
    # batches on small graphs can instead fill the device with independent
    # single-block traversals. The heap is retained for older devices.
    n = graph.n
    num_sources = n if chosen is None else len(chosen)
    offsets, indices, weights = graph.csr(weight)
    source_base = 0
    if (
        chosen is not None
        and chosen[-1] - chosen[0] == num_sources - 1
        and chosen == list(range(chosen[0], chosen[-1] + 1))
    ):
        source_base, chosen = chosen[0], None
    jobs = range(source_base, source_base + num_sources) if chosen is None else chosen
    if weight is not None:
        from ._source_reduction import reduce_sources

        scores = reduce_sources(
            graph, devices, weight, jobs, op == "bc", normalized, endpoints, companion
        )
        if scores is not None:
            return scores
    if (
        op == "closeness"
        and weight is None
        and bit_parallel_closeness(
            n,
            len(indices),
            num_sources,
            graph.profile.diameter_lower_bound if graph.profile is not None else 0,
        )
    ):
        from ._bit_closeness import closeness

        scores = closeness(graph, devices, chosen, num_sources, base=source_base)
        if scores is not None:
            return scores
    profile = _centrality_profile(graph, len(indices)) if weight is None else None
    if (
        weight is None
        and n < (1 << 31) - 1
        and len(indices) < 1 << 31
        and _share_source(
            op,
            n,
            len(indices),
            num_sources,
            len(devices),
            profile,
        )
    ):
        from ._source_reduction import grid_betweenness
        from ._source_reduction import reduce_sources

        if op == "bc":
            scores = grid_betweenness(
                graph, devices, jobs, normalized, endpoints, companion
            )
        else:
            scores = reduce_sources(
                graph, devices, None, jobs, False, normalized, endpoints
            )
        if scores is not None:
            return scores
    ids = None if chosen is None else np.asarray(chosen, dtype=np.int64)
    parallel_frontier = weight is None and max(n, len(indices)) < np.iinfo(np.int32).max
    if parallel_frontier:
        row_bytes = n * 16 if op == "bc" else n * 4 + ((n + 31) // 32) * 4
    else:
        row_bytes = n * 48
    partials = []
    scale = getattr(graph, "distance_scale", 1.0)
    check_steps = getattr(graph, "check_steps", None)
    for d, lo, hi in _parts(num_sources, devices, getattr(graph, "rates", None)):
        with cp.cuda.Device(d):
            topology = graph.device_cache(
                d,
                "forward.i32" if parallel_frontier else ("centrality-topology",),
                lambda: (
                    cp.asarray(
                        offsets, dtype=cp.int32 if parallel_frontier else cp.int64
                    ),
                    cp.asarray(
                        indices, dtype=cp.int32 if parallel_frontier else cp.int64
                    ),
                ),
                dependency=None,
            )
            data = topology
            if not parallel_frontier:

                def upload():
                    values = cp.asarray(
                        weights if weight is not None else np.ones(1), dtype=cp.float64
                    )
                    if scale != 1.0:
                        values *= scale
                    return values

                edge_weights = graph.device_cache(
                    d,
                    ("centrality-distances", weight, scale),
                    upload,
                    dependency=weight,
                )
                data = (*topology, edge_weights)
            source_count = hi - lo
            aggregate = (
                cp.zeros(n + (source_count if companion is not None else 0))
                if op == "bc"
                else cp.empty(1)
            )
            # 0 = closeness, 1 = Brandes, 2 = both. Paired scalars travel
            # in the same host copy as the per-device score vector.
            mode = 2 if companion is not None else int(op == "bc")
            if row_bytes * min(512, source_count) <= 4 << 20:
                # A device-wide memory query can stall a short source batch.
                budget = 4 << 20
            else:
                free, _ = cp.cuda.runtime.memGetInfo()
                budget = max(row_bytes, min(centrality_workspace(profile), free // 32))
            batch = min(512, source_count, max(1, budget // row_bytes))
            # Upload caller-specified IDs once when they fit alongside the rows.
            # Very long lists retain bounded batches. Contiguous IDs need no upload.
            uploaded = None
            if ids is not None:
                budget += ids.itemsize
                with_ids = (budget - source_count * ids.itemsize) // row_bytes
                if with_ids >= 1:
                    batch = min(batch, with_ids)
                    uploaded = cp.asarray(ids[lo:hi])
                else:
                    batch = min(batch, max(1, budget // (row_bytes + ids.itemsize)))
            shape = (batch, n)
            if parallel_frontier:
                dist_shape = shape if op == "bc" else (batch, (n + 31) // 32)
                distances = cp.empty(dist_shape, dtype=np.int32)
                order = cp.empty(shape, dtype=np.int32)
                bc_shape = shape if op == "bc" else (1,)
                sigma = cp.empty(bc_shape)
                state = (distances, order, sigma)
            else:
                state = (
                    cp.empty(shape),
                    cp.empty(shape),
                    cp.empty(shape),
                    cp.empty(shape, dtype=np.int64),
                    cp.empty(shape, dtype=np.int64),
                    cp.empty(shape, dtype=np.int64),
                )
            if companion is not None:
                cs = aggregate[n:]
            else:
                cs = cp.empty(hi - lo) if op == "closeness" else cp.empty(1)
            reuse_rows = parallel_frontier and (ids is None or uploaded is not None)
            group = source_count if reuse_rows else batch
            for begin in range(lo, hi, group):
                end = min(hi, begin + group)
                if ids is None:
                    selected = np.uint64(
                        0
                    )  # CUDA derives the ID from the source offset.
                elif uploaded is not None:
                    selected = uploaded[begin - lo : end - lo]
                else:
                    selected = cp.asarray(ids[begin:end])
                scores = cs[begin - lo : end - lo] if mode != 1 else cs
                if parallel_frontier:
                    _kernel("centrality_frontier")(
                        (min(batch, end - begin),),
                        (
                            centrality_threads(
                                n, len(indices), source_count, op == "bc"
                            ),
                        ),
                        (
                            *data[:2],
                            selected,
                            np.int64(source_base + begin),
                            *state,
                            aggregate,
                            scores,
                            np.int32(n),
                            np.int64(end - begin),
                            np.int32(mode),
                            np.int32(endpoints),
                        ),
                    )
                else:
                    _run_rows(
                        "centrality",
                        end - begin,
                        (
                            *data,
                            selected,
                            np.int64(source_base + begin),
                            *state,
                            aggregate,
                            scores,
                            np.int64(n),
                            np.int64(end - begin),
                            np.int32(mode),
                            np.int32(endpoints),
                            np.int32(weight is not None),
                        ),
                    )
                    if check_steps is not None:
                        check_steps(d, *data, state[0], end - begin)
            partials.append((d, (aggregate if op == "bc" else cs)))
    if check_steps is not None:
        graph.verify()
    if op == "closeness":
        if getattr(graph, "device_output", False):
            from ._device_output import rows

            return rows(partials)
        result = gather_rows(partials)
        return result if getattr(graph, "array_output", False) else result_list(result)
    from ._source_reduction import _scores

    return _scores(
        partials,
        True,
        normalized,
        endpoints,
        n,
        graph.directed,
        getattr(graph, "array_output", False),
        companion,
        device_output=getattr(graph, "device_output", False),
    )


def run(op, graph, devices, **kw):
    kw.pop("n_workers", None)
    if op == "pr":
        return _pagerank(graph, devices, **kw)
    if op == "wcc":
        from ._components import components

        return components(graph, devices)
    if op in EGO_NAMES or op == "ego_metrics":
        return _ego(op, graph, devices, **kw)
    return _centrality(op, graph, devices, **kw)


_CUDA = r"""
extern "C" __global__ void centrality(const long long* offsets, const long long* cols,
    const double* weights, const long long* sources, long long source_begin, double* distances, double* multiplicity,
    double* dependency, long long* visit_order, long long* heaps, long long* positions, double* scores,
    double* closeness, long long n, long long batch, int bc, int endpoints, int weighted) {
    long long t = (long long)blockDim.x*blockIdx.x + threadIdx.x;
    if (t >= batch) return;
    double* d = distances+t*n;
    double* sigma = multiplicity+t*n;
    double* delta = dependency+t*n;
    long long* order = visit_order+t*n;
    long long* heap = weighted ? heaps+t*n : heaps;
    long long* position = weighted ? positions+t*n : positions;
    for (long long v=0; v<n; ++v) { d[v] = __longlong_as_double(0x7ff0000000000000LL); sigma[v]=0.; delta[v]=0.; if (weighted) position[v]=-1; }
    long long source=sources ? sources[t] : source_begin+t, head=0, tail=0;
    double distance_sum=0.;
    d[source]=0.; sigma[source]=1.;
    long long heap_size=0;
    if (!weighted) order[tail++] = source;
    else { heap[heap_size++] = source; position[source]=0; }
    while (true) {
        long long v=-1;
        if (!weighted) {
            if (head == tail) break;
            v = order[head++];
        } else {
            if (heap_size==0) break;
            v=heap[0];
            long long last=heap[--heap_size];
            if (heap_size) {
                long long at=0;
                for (long long child=1; child<heap_size; child=2*at+1) {
                    if (child+1<heap_size && d[heap[child+1]]<d[heap[child]]) ++child;
                    if (d[last]<=d[heap[child]]) break;
                    heap[at]=heap[child]; position[heap[at]]=at; at=child;
                }
                heap[at]=last; position[last]=at;
            }
            position[v]=-2; order[tail++]=v;
        }
        distance_sum += d[v];
        for (long long j=offsets[v]; j<offsets[v+1]; ++j) {
            long long w=cols[j];
            double candidate=d[v]+(weighted ? weights[j] : 1.);
            if (candidate < d[w]) {
                d[w]=candidate; sigma[w]=sigma[v];
                if (!weighted) { order[tail++]=w; }
                else {
                    long long at=position[w]>=0 ? position[w] : heap_size++;
                    while (at>0) {
                        long long parent=(at-1)/2;
                        if (d[heap[parent]]<=candidate) break;
                        heap[at]=heap[parent]; position[heap[at]]=at; at=parent;
                    }
                    heap[at]=w; position[w]=at;
                }
            } else if (candidate == d[w]) sigma[w]+=sigma[v];
        }
    }
    if (bc!=1) {
        double reached=(double)tail-1.;
        closeness[t] = distance_sum>0. && n>1 ? (reached*reached/(n-1.))/distance_sum : 0.;
        if (!bc) return;
    }
    if (endpoints) atomicAdd(scores+source,(double)(tail-1));
    for (long long k=tail; k>0; --k) {
        long long v=order[k-1];
        double sum=isfinite(sigma[v]) ? 0. : __longlong_as_double(0x7ff8000000000000LL);
        for (long long j=offsets[v]; j<offsets[v+1]; ++j) {
            long long w=cols[j];
            if (isfinite(d[w]) && d[v]+(weighted ? weights[j] : 1.) == d[w])
                sum += sigma[v] / sigma[w] * (1.+delta[w]);
        }
        delta[v]=sum;
        if (v != source) atomicAdd(scores+v,sum + endpoints);
    }
}
"""
