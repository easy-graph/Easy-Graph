"""Vertex- and edge-sharded topology algorithms for a single CUDA host."""

from functools import lru_cache

import numpy as np

from ._cooperative_cuda import UnsupportedInput
from ._cooperative_cuda import gather_rows
from ._cooperative_cuda import split_rows as _chunks
from ._prepared_graph import result_mapping


_CUDA = r"""
typedef long long Index;

__device__ double intersect_before(Index stop, const Index* col, const double* weight,
        Index a, Index end_a, Index b, Index end_b) {
    if (end_a-a > end_b-b) {
        Index t = a; a = b; b = t;
        t = end_a; end_a = end_b; end_b = t;
    }
    double sum = 0;
    // Hubs have many low-degree neighbours. Probe the longer sorted row
    // when scanning it would cost substantially more than binary search.
    const bool probe = end_b-b > 8*(end_a-a);
    while (a < end_a && b < end_b && col[a] < stop) {
        if (probe) {
            Index lo = b, hi = end_b;
            while (lo < hi) {
                const Index mid = lo + (hi-lo)/2;
                if (col[mid] < col[a]) lo = mid+1; else hi = mid;
            }
            b = lo;
            if (b < end_b && col[a] == col[b]) { sum += weight[a]*weight[b]; ++b; }
            ++a;
        } else if (col[a] < col[b]) ++a;
        else if (col[b] < col[a]) ++b;
        else { sum += weight[a] * weight[b]; ++a; ++b; }
    }
    return sum;
}

__device__ double triangle_sum(const Index* ptr, const Index* col,
        const double* weights, const double* denom, const Index* row_of,
        int localized, Index rv, Index start, Index end) {
    if (!denom[rv]) return 0.0;
    // Normalize before multiplying or summing, including across hub segments.
    // Each unordered neighbour pair contributes to both orientations.
    const double factor = 2.0 / denom[rv];
    const int lane = threadIdx.x & 31;
    double sum = 0;
    for (Index e = start + lane; e < end; e += 32) {
        const Index u = col[e], ru = localized ? row_of[u] : u;
        sum += (factor * weights[e]) * intersect_before(u, col, weights,
                         ptr[rv], ptr[rv+1], ptr[ru], ptr[ru+1]);
    }
    for (int shift = 16; shift; shift /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, shift);
    return sum;
}

extern "C" __global__ void clustering(const Index* ptr, const Index* col,
        const double* weights, const double* denom, const Index* row_of,
        int localized, const Index* queries, Index query_base, Index count,
        Index hub_threshold, double* output) {
    const Index i = ((Index)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= count) return;
    const Index v = query_base < 0 ? queries[i] : query_base+i;
    const Index rv = localized ? row_of[v] : v;
    if (hub_threshold && ptr[rv+1]-ptr[rv] > hub_threshold) return;
    const double sum = triangle_sum(ptr, col, weights, denom, row_of, localized,
                                    rv, ptr[rv], ptr[rv+1]);
    if (!(threadIdx.x & 31)) output[i] = sum;
}

extern "C" __global__ void clustering_hub_segments(const Index* ptr, const Index* col,
        const double* weights, const double* denom, const Index* row_of, int localized,
        const Index* centre, const Index* begin, Index width, Index count, double* partial) {
    const Index i = ((Index)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= count) return;
    const Index v = centre[i], rv = localized ? row_of[v] : v;
    const Index first = ptr[rv]+begin[i], end = first+width;
    const double sum = triangle_sum(ptr, col, weights, denom, row_of, localized, rv,
                                     first, end < ptr[rv+1] ? end : ptr[rv+1]);
    if (!(threadIdx.x & 31)) partial[i] = sum;
}

extern "C" __global__ void clustering_hub_sum(const Index* hubs, const Index* prefix,
        const double* partial, Index first, Index count, double* output) {
    const Index i = (Index)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    double sum = 0;
    for (Index k = prefix[i]; k < prefix[i+1]; ++k) sum += partial[k];
    output[hubs[i]-first] = sum;
}

extern "C" __global__ void scc_trim(const Index* outptr, const Index* outcol,
        const Index* inptr, const Index* incol, const Index* region,
        Index first, Index count, unsigned char* trim) {
    const Index i = (Index)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const Index v = first+i, group = region[v];
    bool out = false, in = false;
    if (group >= 0) {
        for (Index p = outptr[i]; p < outptr[i+1] && !out; ++p)
            out = outcol[p] != v && region[outcol[p]] == group;
        for (Index p = inptr[i]; p < inptr[i+1] && !in; ++p)
            in = incol[p] != v && region[incol[p]] == group;
    }
    trim[i] = group >= 0 && !(out && in);
}

extern "C" __global__ void forest_candidates(const Index* u, const Index* v,
        const Index* components, Index count, Index offset, unsigned long long* best) {
    const Index e = (Index)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= count) return;
    const Index a = components[u[e]], b = components[v[e]];
    if (a != b) {
        // Input edges are stably ordered by (weight, original edge index).
        atomicMin(best+a, (unsigned long long)(offset+e));
        atomicMin(best+b, (unsigned long long)(offset+e));
    }
}
"""


@lru_cache(maxsize=None)
def _kernel(name):
    import cupy as cp

    return cp.RawKernel(_CUDA, name)


def _launch(name, count, args, *, warp=False):
    threads = count * (32 if warp else 1)
    _kernel(name)(((threads + 127) // 128,), (128,), args)


def _clustering_view(graph, weight):
    if graph.compact:
        from ._csr_metrics import clustering_projection

        with np.errstate(under="ignore"):
            ptr, col, values, denom = clustering_projection(graph.original, weight)
        if values is None:
            values = np.broadcast_to(1.0, col.shape)
        return ptr.astype(np.int64), col.astype(np.int64), values, denom

    from scipy.sparse import coo_matrix

    u, v, values = graph.edges(weight)
    scale = 1
    if weight is not None and len(values):
        # Python's ordered max can ignore a later NaN, even on a loop.
        maximum, minimum = values.max(), values.min()
        if not (np.isfinite(maximum) and np.isfinite(minimum)):
            raise UnsupportedInput("GPU clustering requires finite edge weights")
        scale = maximum or -float(minimum) or 1
    keep = u != v
    if keep.all():
        existing = (
            graph.cached_adjacency() if not graph.directed and weight is None else None
        )
        if existing is not None:
            ptr, col = existing
            degree = np.diff(ptr).astype(np.float64)
            return ptr, col, np.ones(len(col)), degree * (degree - 1)
    else:
        u, v = u[keep], v[keep]
        if weight is not None:
            values = values[keep]
    if weight is not None:
        with np.errstate(over="ignore", under="ignore"):
            values = values / scale
        if not np.isfinite(values).all():
            raise UnsupportedInput("Normalized clustering weights exceed FP64 range")
        np.cbrt(values, out=values)
    # Fagiolo's directed coefficient uses the symmetric sum of the cube
    # roots. Reciprocal arcs contribute separately to both degree and mass.
    row = np.concatenate((u, v))
    col = np.concatenate((v, u))
    entries = (
        np.tile(values, 2) if weight is not None else np.broadcast_to(1.0, row.shape)
    )
    matrix = coo_matrix((entries, (row, col)), shape=(graph.n, graph.n)).tocsr()
    degree = np.bincount(row, minlength=graph.n).astype(np.float64)
    denominator = degree * (degree - 1)
    if graph.directed:
        reciprocal = degree - np.diff(matrix.indptr)
        denominator = 2 * (denominator - 2 * reciprocal)
    return (
        matrix.indptr.astype(np.int64),
        matrix.indices.astype(np.int64),
        matrix.data,
        denominator,
    )


_WORK_BLOCK = 1 << 18


def _clustering_work(ptr, col):
    degree = np.diff(ptr).astype(np.int64, copy=False)
    prefix = np.empty(len(ptr), dtype=np.int64)
    prefix[0] = 0
    np.square(degree, out=prefix[1:])
    prefix[1:] += 1
    np.cumsum(prefix, out=prefix)
    # Sample the cumulative neighbour cost at CSR row ends only. A hub
    # can span several blocks and isolates can share the same offset.
    first = ptr.searchsorted(0, side="right")
    total = 0
    for start in range(0, len(col), _WORK_BLOCK):
        costs = degree[col[start : start + _WORK_BLOCK]]
        np.cumsum(costs, out=costs)
        end = ptr.searchsorted(start + len(costs), side="right")
        for lo in range(first, end, _WORK_BLOCK):
            hi = min(lo + _WORK_BLOCK, end)
            prefix[lo:hi] += total + costs[ptr[lo:hi] - start - 1]
        total += costs[-1]
        del costs
        first = end
    return prefix


def _balanced_centres(prefix, devices, rates=None):
    n = len(prefix) - 1
    count = min(n, len(devices))
    lo = 0
    total = sum(rates[:count]) if rates else count
    cumulative = 0
    for j, device in enumerate(devices[:count], start=1):
        cumulative += rates[j - 1] if rates else 1
        threshold = int(prefix[-1]) * cumulative // total
        cut = n if j == count else np.searchsorted(prefix, int(threshold))
        hi = min(n - count + j, max(lo + 1, int(cut)))
        yield device, lo, hi
        lo = hi


def _clustering_rows(host, lo, hi):
    """Upload only rows touched by this device's query interval and its halo."""
    import cupy as cp

    from scipy.sparse import csr_matrix

    ptr, col, weight, denominator = host
    n = len(denominator)
    needed = np.unique(np.r_[np.arange(lo, hi), col[ptr[lo] : ptr[hi]]])
    # On graphs with little locality, keeping the existing layout saves a
    # mapping and a host-side CSR gather. The pointer is unused in that case.
    if len(needed) >= 0.9 * n:
        device = tuple(cp.asarray(a) for a in host)
        return (*device, device[0], False)
    matrix = csr_matrix((weight, col, ptr), shape=(n, n))[needed]
    row_of = np.full(n, -1, dtype=np.int64)
    row_of[needed] = np.arange(len(needed))
    return (
        cp.asarray(matrix.indptr, dtype=cp.int64),
        cp.asarray(matrix.indices, dtype=cp.int64),
        cp.asarray(matrix.data),
        cp.asarray(denominator[needed]),
        cp.asarray(row_of),
        True,
    )


_HUB_DEGREE = 512
_SEGMENT_EDGES = 64


def _hub_plan(ptr, lo, hi):
    degree = np.diff(ptr[lo : hi + 1])
    offsets = np.flatnonzero(degree > _HUB_DEGREE)
    if not offsets.size:
        return None
    hubs = offsets + lo
    counts = (degree[offsets] + _SEGMENT_EDGES - 1) // _SEGMENT_EDGES
    prefix = np.r_[0, np.cumsum(counts, dtype=np.int64)]
    # Only hubs need workspace. Each segment scans different incident edges.
    owners = np.repeat(hubs, counts)
    begin = (np.arange(len(owners)) - np.repeat(prefix[:-1], counts)) * _SEGMENT_EDGES
    return hubs, prefix, owners, begin


def _clustering(graph, devices, nodes=None, weight=None, n_workers=None):
    import cupy as cp

    if (
        nodes is None
        and weight is None
        and not graph.directed
        and 0 < graph.n < 1 << 26
    ):
        from ._triangles import simple_clustering

        result = simple_clustering(graph, devices, _HUB_DEGREE)
        if result is not None:
            return result
    scalar = nodes in graph.original
    if nodes is None:
        selected = graph.labels
        query = None
    else:
        selected = list(graph.original.nbunch_iter(nodes))
        query = np.asarray([graph.index[v] for v in selected], dtype=np.int64)
    if not selected:
        if getattr(graph, "array_output", False):
            return np.empty(0, dtype=np.float64)
        return {}
    key = ("cooperative.clustering", weight)
    host = graph.host_cache(
        key, lambda: _clustering_view(graph, weight), dependency=weight
    )
    if nodes is None and len(devices) > 1:
        work = graph.host_cache(
            "cooperative.clustering_work",
            lambda: _clustering_work(host[0], host[1]),
            dependency=None,
        )
        chunks = _balanced_centres(work, devices, getattr(graph, "rates", None))
    else:
        chunks = _chunks(len(selected), devices, getattr(graph, "rates", None))
    pending = []
    for device, lo, hi in chunks:
        with cp.cuda.Device(device):
            if nodes is None and len(devices) > 1:
                *view, row_of, localized = graph.device_cache(
                    device,
                    (key, lo, hi),
                    lambda: _clustering_rows(host, lo, hi),
                    dependency=weight,
                )
            else:
                view = graph.device_cache(
                    device,
                    key,
                    lambda: tuple(cp.asarray(a) for a in host),
                    dependency=weight,
                )
                row_of, localized = view[0], False
            hub_key = ("cooperative.clustering_hubs", lo, hi)
            plan = (
                graph.host_cache(
                    hub_key, lambda: _hub_plan(host[0], lo, hi), dependency=None
                )
                if query is None
                else None
            )
            targets = view[0] if query is None else cp.asarray(query[lo:hi])
            output = cp.empty(hi - lo, dtype=cp.float64)
            _launch(
                "clustering",
                hi - lo,
                (
                    *view,
                    row_of,
                    np.int32(localized),
                    targets,
                    np.int64(lo if query is None else -1),
                    np.int64(hi - lo),
                    np.int64(_HUB_DEGREE if plan is not None else 0),
                    output,
                ),
                warp=True,
            )
            if plan is not None:
                hubs, prefix, owners, begin = graph.device_cache(
                    device,
                    hub_key,
                    lambda: tuple(cp.asarray(a) for a in plan),
                    dependency=None,
                )
                partial = cp.empty(len(owners), dtype=cp.float64)
                _launch(
                    "clustering_hub_segments",
                    len(owners),
                    (
                        *view,
                        row_of,
                        np.int32(localized),
                        owners,
                        begin,
                        np.int64(_SEGMENT_EDGES),
                        np.int64(len(owners)),
                        partial,
                    ),
                    warp=True,
                )
                _launch(
                    "clustering_hub_sum",
                    len(hubs),
                    (
                        hubs,
                        prefix,
                        partial,
                        np.int64(lo),
                        np.int64(len(hubs)),
                        output,
                    ),
                )
            pending.append((device, output))
    if getattr(graph, "device_output", False):
        from ._device_output import rows

        return rows(pending)
    values = gather_rows(pending)
    if getattr(graph, "array_output", False):
        return values
    result = result_mapping(selected, values)
    return result[nodes] if scalar else result


def _incidences(graph):
    # Two incidences per edge. Reciprocal directed edges count twice and
    # an undirected loop contributes two, matching total degree.
    if graph.compact and not graph.directed and not graph.original._loop_count:
        ptr, col, _ = graph.csr()
        return ptr.astype(np.int64), col
    u, v, _ = graph.edges()
    row, col = np.concatenate((u, v)), np.concatenate((v, u))
    order = np.argsort(row, kind="stable")
    ptr = np.r_[0, np.cumsum(np.bincount(row, minlength=graph.n), dtype=np.int64)]
    return ptr, col[order]


def _row_shards(graph, devices, views, key):
    import cupy as cp

    shards = []
    for device, lo, hi in _chunks(graph.n, devices):
        with cp.cuda.Device(device):

            def copy():
                arrays = []
                for ptr, col in views:
                    start, end = ptr[lo], ptr[hi]
                    arrays.extend(
                        (
                            cp.asarray(ptr[lo : hi + 1] - start, dtype=cp.int64),
                            cp.asarray(col[start:end], dtype=cp.int64),
                        )
                    )
                return tuple(arrays)

            data = graph.device_cache(device, (key, lo, hi), copy, dependency=None)
            shards.append((device, lo, hi, data))
    return shards


def _kcore(graph, devices):
    from ._peeling import core_numbers

    if graph.n == 0:
        return np.empty(0, dtype=np.int64) if graph.array_output else []
    result = core_numbers(graph, devices)
    if result is not None:
        return result
    ptr, col = graph.host_cache(
        "cooperative.incidences", lambda: _incidences(graph), dependency=None
    )
    core = np.diff(ptr)
    shards = _row_shards(graph, devices, [(ptr, col)], "cooperative.incidences")
    from ._relaxation import fixed_point

    dense = getattr(graph, "array_output", False)
    result = fixed_point(shards, core)
    return result.astype(np.int64, copy=False) if dense else result.tolist()


def _singletons(shards, regions):
    import cupy as cp

    pending = []
    for device, lo, hi, view in shards:
        with cp.cuda.Device(device):
            output = cp.empty(hi - lo, dtype=cp.uint8)
            _launch(
                "scc_trim",
                hi - lo,
                (*view, regions[device], np.int64(lo), np.int64(hi - lo), output),
            )
            pending.append((device, output))
    return gather_rows(pending).view(np.bool_)


def _broadcast(shards, values):
    import cupy as cp

    arrays = {}
    for device, _, _, _ in shards:
        with cp.cuda.Device(device):
            arrays[device] = cp.asarray(values)
    return arrays


def _scc(graph, devices):
    from easygraph import EasyGraphNotImplemented

    if not graph.directed:
        raise EasyGraphNotImplemented("not implemented for undirected type")
    from ._strong import strong

    result = strong(graph, devices)
    if result is not None:
        return result

    from ._components import materialize_components
    from ._relaxation import fixed_point

    # More than two GPUs, 64-bit edge offsets or no cooperative grid.
    # Split rows across all requested devices. An exchange contains just the
    # two IDs at each vertex. Region refinement is identical to _strong.
    if graph.n >= 1 << 31:
        raise UnsupportedInput("SCC vertex IDs exceed signed int32")
    forward = graph.csr()[:2]
    reverse = graph.csr(reverse=True)[:2]
    shards = _row_shards(graph, devices, (forward, reverse), "cooperative.scc")
    region = np.zeros(graph.n, dtype=np.int64)
    labels = np.arange(graph.n, dtype=np.int32)
    seeds = labels.astype(np.int64) * ((1 << 32) + 1)
    while np.any(region >= 0):
        regions = _broadcast(shards, region)
        trim = _singletons(shards, regions)
        if trim.any():
            region[trim] = -1
            if not np.any(region >= 0):
                break
            regions = _broadcast(shards, region)
        state = fixed_point(shards, np.where(region < 0, -1, seeds), regions)
        lower = state.astype(np.int32)
        done = (state >= 0) & (lower == (state >> 32))
        labels[done] = lower[done]
        state[done] = -1
        region = state
    return materialize_components(graph, labels)


def _forest_order(graph, weight, ignore_nan, u, v, w):
    def order():
        invalid = np.isnan(w)
        if not ignore_nan and invalid.any():
            i = int(np.flatnonzero(invalid)[0])
            raise ValueError(
                f"NaN found as an edge weight on ({graph.labels[u[i]]},"
                f" {graph.labels[v[i]]})"
            )
        valid = np.flatnonzero((u != v) & ~invalid)
        return valid[np.argsort(w[valid], kind="stable")]

    return graph.host_cache(
        ("cooperative.mst.edges", weight, ignore_nan), order, dependency=weight
    )


def _forest_shards(graph, devices, weight, ignore_nan, u, v, ranked):
    import cupy as cp

    shards = []
    for device, lo, hi in _chunks(len(ranked), devices):
        with cp.cuda.Device(device):

            def copy():
                ids = ranked[lo:hi]
                return cp.asarray(u[ids]), cp.asarray(v[ids])

            data = graph.device_cache(
                device,
                ("cooperative.mst", lo, hi, weight, ignore_nan),
                copy,
                dependency=weight,
            )
            shards.append((device, lo, hi, data))
    return shards


def _candidate_edges(shards, component, count):
    """Reduce lightest outgoing edge ranks for the same cuts across devices."""
    import cupy as cp

    pending = []
    for device, lo, hi, (u, v) in shards:
        with cp.cuda.Device(device):
            best = cp.full(len(component), count, dtype=cp.uint64)
            labels = cp.asarray(component)
            _launch(
                "forest_candidates",
                hi - lo,
                (u, v, labels, np.int64(hi - lo), np.int64(lo), best),
            )
            pending.append((device, best, labels))
    choices = None
    for device, best, _ in pending:
        with cp.cuda.Device(device):
            if choices is None:
                choices = best.get()
            else:
                np.minimum(choices, best.get(), out=choices)
    return choices


def _forest_boruvka(n, u, v, ranked, shards):
    parent = np.arange(n, dtype=np.int64)
    forest = []
    while shards:
        best = _candidate_edges(shards, parent, len(ranked))
        roots = np.flatnonzero(best < len(ranked))
        if not len(roots):
            break
        chosen = best[roots].astype(np.int64)
        edges = ranked[chosen]
        a, b = parent[u[edges]], parent[v[edges]]
        other = np.where(roots == a, b, a)
        parent[roots] = other
        # A strict edge ordering rules out any cycle longer than two.
        # Two components choosing each other selected the same edge.
        duplicate = (parent[other] == roots) & (roots < other)
        parent[roots[duplicate]] = roots[duplicate]
        forest.append(np.sort(chosen[~duplicate]))
        # Pointer jumping contracts all chosen edges in parallel.
        while True:
            following = parent[parent]
            if np.array_equal(following, parent):
                break
            parent = following
        if len(roots) == 2:
            break
    return np.concatenate(forest) if forest else np.empty(0, dtype=np.int64)


def _forest_prim(n, u, v, ranked, chosen):
    from heapq import heappop
    from heapq import heappush

    if len(chosen) >= 128:
        from ._prepared_graph import _native

        order = getattr(_native(), "_graph_prim_order", None)
        if order is not None:
            return order(n, u, v, ranked, np.asarray(chosen, dtype=np.int64))
    # Under the strict (weight, input position) order, the minimum edge
    # crossing *any* cut is in the forest. Prim can use this sparse subset
    # without a device-to-host synchronization for every new vertex.
    graph = [[] for _ in range(n)]
    for rank in chosen.tolist():
        e = ranked[rank]
        a, b = int(u[e]), int(v[e])
        graph[a].append((rank, b))
        graph[b].append((rank, a))
    seen = bytearray(n)
    forest = []
    for root, adj in enumerate(graph):
        if seen[root]:
            continue
        seen[root] = 1
        heap = []
        for item in adj:
            heappush(heap, item)
        while heap:
            rank, vtx = heappop(heap)
            if seen[vtx]:
                continue
            seen[vtx] = 1
            forest.append(int(ranked[rank]))
            for item in graph[vtx]:
                if not seen[item[1]]:
                    heappush(heap, item)
    return forest


def _mst(graph, devices, weight="weight", algorithm="kruskal", ignore_nan=False):
    from easygraph import EasyGraphNotImplemented

    if graph.directed:
        raise EasyGraphNotImplemented(
            "minimum spanning trees require an undirected graph"
        )
    if algorithm not in {"kruskal", "boruvka", "borůvka", "prim"}:
        raise ValueError(f"{algorithm} is not a valid choice for an algorithm.")
    from ._forest import run as _resident_forest

    # Equal-cost ties and the selected attribute dictionaries use public edge order.
    u, v, w = graph.edges(weight, ordered=True)
    ranked = _forest_order(graph, weight, ignore_nan, u, v, w)
    device_edges = getattr(graph, "device_output", False) and algorithm != "prim"
    chosen = _resident_forest(
        graph,
        devices,
        weight,
        ignore_nan,
        u,
        v,
        ranked,
        algorithm in ("boruvka", "borůvka"),
        device_edges,
    )
    if device_edges and chosen is not None:
        return chosen
    if chosen is None:
        shards = _forest_shards(graph, devices, weight, ignore_nan, u, v, ranked)
        chosen = _forest_boruvka(graph.n, u, v, ranked, shards)
    return _forest_result(graph, algorithm, u, v, ranked, chosen)


def _forest_result(graph, algorithm, u, v, ranked, chosen):
    if algorithm == "prim":
        selected = _forest_prim(graph.n, u, v, ranked, chosen)
    else:
        if algorithm == "kruskal":
            chosen.sort()
        selected = ranked[chosen]
    if getattr(graph, "array_output", False):
        edges = np.empty((len(selected), 2), dtype=np.int64)
        edges[:, 0] = u[selected]
        edges[:, 1] = v[selected]
        return edges
    return _materialize(graph, u, v, selected)


def _materialize(graph, u, v, selected):
    """Build a mutable graph, including independent attributes and isolates."""
    original = graph.original
    if graph.compact:
        from ._csr_metrics import forest_graph

        return forest_graph(original, u, v, selected, graph._orders["endpoints"][2])
    from easygraph.classes.graph import Graph
    from easygraph.functions.path import mst

    def records():
        # A subclass's public edge mappings can differ from its adjacency.
        labels, attrs = graph.labels, graph._attrs
        for edge in selected:
            yield labels[u[edge]], labels[v[edge]], attrs[edge]

    if type(original) is Graph and original.edge_attr_dict_factory is dict:
        result = Graph()
        rows = None
        if graph.n >= 256 and type(graph.labels) is tuple:
            from weakref import ref

            from easygraph.classes.graph import _CacheAwareEdgeAttrDict

            from ._prepared_graph import _native

            native = _native()
            unpack = getattr(native, "_graph_unpack_forest", None)
            flat = getattr(native, "_graph_forest_edges", None) if unpack else None
            if not (
                result.node_attr_dict_factory is dict
                and result.node_dict_factory is dict
                and result.adjlist_outer_dict_factory is dict
                and result.adjlist_inner_dict_factory is dict
            ):
                flat = None
            build = flat or getattr(native, "_graph_forest", None)
            if build is not None:
                owner = ref(result)

                def new_attributes():
                    attrs = dict.__new__(_CacheAwareEdgeAttrDict)
                    attrs._owner_ref = owner
                    return attrs

                rows = build(
                    graph.labels,
                    u,
                    v,
                    graph._attrs,
                    np.asarray(selected, dtype=np.int64),
                    _CacheAwareEdgeAttrDict,
                    (
                        native._GraphAttributeFactory(_CacheAwareEdgeAttrDict, owner)
                        if flat is not None
                        else new_attributes
                    ),
                )
                if rows is not None:
                    if flat is None:
                        result._node, result._adj = rows
                    else:
                        # Cache eviction or an edit through an exposed edge
                        # must never retire the only copy of the topology.
                        make_nodes = getattr(native, "_graph_forest_node_rows", None)
                        result._pending_forest = (unpack, rows, make_nodes)
                        del result._node, result._adj
                    result._node_index = graph.index.copy()
                    result._id = graph.n
                    result._clear_cache()
        if rows is not None:
            empty_attrs = getattr(native, "_graph_empty_node_attrs", None)
            mst._copy_tree_attributes(result, original, empty_attrs=empty_attrs)
            return result
        if mst._populate_mst_tree_fast(result, original, records(), edge_data=True):
            return result
    return mst._spanning_tree(original, records())


def run(op, graph, devices, **kwargs):
    functions = {"lcc": _clustering, "scc": _scc, "kcore": _kcore, "mst": _mst}
    return functions[op](graph, devices, **kwargs)
