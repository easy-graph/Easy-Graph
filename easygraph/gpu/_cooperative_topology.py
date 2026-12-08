"""Vertex- and edge-sharded topology algorithms for a single CUDA host."""

from functools import lru_cache

import numpy as np

from ._cooperative_cuda import gather_rows, split_rows as _chunks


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
        const double* weights, const Index* row_of, int localized, Index rv,
        Index start, Index end) {
    const int lane = threadIdx.x & 31;
    double sum = 0;
    for (Index e = start + lane; e < end; e += 32) {
        const Index u = col[e], ru = localized ? row_of[u] : u;
        // Each unordered neighbour pair contributes to both orientations.
        sum += 2 * weights[e] * intersect_before(u, col, weights,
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
    const double sum = triangle_sum(ptr, col, weights, row_of, localized, rv, ptr[rv], ptr[rv+1]);
    if (!(threadIdx.x & 31)) output[i] = denom[rv] == 0 ? 0.0 : sum / denom[rv];
}

extern "C" __global__ void clustering_hub_segments(const Index* ptr, const Index* col,
        const double* weights, const Index* row_of, int localized, const Index* centre,
        const Index* begin, Index width, Index count, double* partial) {
    const Index i = ((Index)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= count) return;
    const Index v = centre[i], rv = localized ? row_of[v] : v;
    const Index first = ptr[rv]+begin[i], end = first+width;
    const double sum = triangle_sum(ptr, col, weights, row_of, localized, rv,
                                     first, end < ptr[rv+1] ? end : ptr[rv+1]);
    if (!(threadIdx.x & 31)) partial[i] = sum;
}

extern "C" __global__ void clustering_hub_sum(const Index* hubs, const Index* prefix,
        const double* partial, const double* denom, const Index* row_of,
        int localized, Index first, Index count, double* output) {
    const Index i = (Index)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const Index v = hubs[i], rv = localized ? row_of[v] : v;
    double sum = 0;
    for (Index k = prefix[i]; k < prefix[i+1]; ++k) sum += partial[k];
    output[v-first] = denom[rv] == 0 ? 0.0 : sum / denom[rv];
}

extern "C" __global__ void refine_core(const Index* ptr, const Index* col,
        const Index* core, Index first, Index count, Index* next) {
    const Index i = (Index)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Index lo = 0, hi = core[first+i];
    // Each vertex converges to the h-index of its neighbours' core numbers.
    while (lo < hi) {
        const Index mid = lo + (hi-lo+1)/2;
        Index qualifying = 0;
        for (Index p = ptr[i]; p < ptr[i+1] && qualifying < mid; ++p)
            qualifying += core[col[p]] >= mid;
        if (qualifying >= mid) lo = mid;
        else hi = mid-1;
    }
    next[i] = lo;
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

extern "C" __global__ void scc_reach(const Index* outptr, const Index* outcol,
        const Index* inptr, const Index* incol, const Index* region,
        const unsigned char* state, Index first, Index count, unsigned char* next) {
    const Index i = (Index)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const Index v = first+i, group = region[v];
    unsigned char bits = state[v];
    if (group >= 0) {
        if (!(bits & 1))
            for (Index p = inptr[i]; p < inptr[i+1] && !(bits & 1); ++p) {
                const Index u = incol[p];
                if (region[u] == group) bits |= state[u] & 1;
            }
        if (!(bits & 2))
            for (Index p = outptr[i]; p < outptr[i+1] && !(bits & 2); ++p) {
                const Index u = outcol[p];
                if (region[u] == group) bits |= state[u] & 2;
            }
    }
    next[i] = bits;
}

extern "C" __global__ void forest_candidates(const Index* u, const Index* v,
        const Index* components, Index count, unsigned long long* best) {
    const Index e = (Index)blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= count) return;
    const Index a = components[u[e]], b = components[v[e]];
    if (a != b) {
        // Input edges are stably ordered by (weight, original edge index).
        atomicMin(best+a, (unsigned long long)e);
        atomicMin(best+b, (unsigned long long)e);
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
    from scipy.sparse import coo_matrix

    u, v, values = graph.edges(weight)
    scale = np.max(values) if weight is not None and len(values) else 1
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
        if scale == 0 and len(values):
            raise ZeroDivisionError("maximum edge weight is zero")
        values = np.cbrt(values / scale)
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


def _clustering_work(ptr, col):
    degree = np.diff(ptr)
    neighbour_prefix = np.r_[0, np.cumsum(degree[col], dtype=np.int64)]
    work = degree * degree + np.diff(neighbour_prefix[ptr]) + 1
    return np.r_[0, np.cumsum(work, dtype=np.int64)]


def _balanced_centres(prefix, devices):
    n = len(prefix) - 1
    count = min(n, len(devices))
    lo = 0
    for j, device in enumerate(devices[:count], start=1):
        cut = np.searchsorted(prefix, int(prefix[-1]) * j // count)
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

    scalar = nodes in graph.original
    if nodes is None:
        selected = graph.labels
        query = None
    else:
        selected = list(graph.original.nbunch_iter(nodes))
        query = np.asarray([graph.index[v] for v in selected], dtype=np.int64)
    if not selected:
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
        chunks = _balanced_centres(work, devices)
    else:
        chunks = _chunks(len(selected), devices)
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
                        *view[:3],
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
                        view[3],
                        row_of,
                        np.int32(localized),
                        np.int64(lo),
                        np.int64(len(hubs)),
                        output,
                    ),
                )
            pending.append((device, output))
    result = dict(zip(selected, memoryview(gather_rows(pending))))
    return result[nodes] if scalar else result


def _incidences(graph):
    # Two incidences per edge. Reciprocal directed edges count twice and
    # an undirected loop contributes two, matching total degree.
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
    import cupy as cp

    if graph.n == 0:
        return []
    ptr, col = graph.host_cache(
        "cooperative.incidences", lambda: _incidences(graph), dependency=None
    )
    core = np.diff(ptr)
    shards = _row_shards(graph, devices, [(ptr, col)], "cooperative.incidences")
    while True:
        pending = []
        for device, lo, hi, view in shards:
            with cp.cuda.Device(device):
                output = cp.empty(hi - lo, dtype=cp.int64)
                _launch(
                    "refine_core",
                    hi - lo,
                    (*view, cp.asarray(core), np.int64(lo), np.int64(hi - lo), output),
                )
                pending.append((device, output))
        following = gather_rows(pending)
        if np.array_equal(following, core):
            return following.tolist()
        core = following


def _scc_round(shards, per_device_region, state=None):
    import cupy as cp

    pending = []
    for device, lo, hi, view in shards:
        with cp.cuda.Device(device):
            output = cp.empty(hi - lo, dtype=cp.uint8)
            args = (*view, per_device_region[device])
            if state is not None:
                args += (cp.asarray(state),)
            _launch(
                "scc_trim" if state is None else "scc_reach",
                hi - lo,
                (*args, np.int64(lo), np.int64(hi - lo), output),
            )
            pending.append((device, output))
    return gather_rows(pending)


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
    forward = graph.csr()[:2]
    reverse = graph.csr(reverse=True)[:2]
    shards = _row_shards(graph, devices, (forward, reverse), "cooperative.scc")
    region = np.zeros(graph.n, dtype=np.int64)
    components = []
    while np.any(region >= 0):
        regions = _broadcast(shards, region)
        # Vertices missing an incoming or outgoing non-loop edge within the
        # current region are singleton SCCs. Trim before choosing each pivot.
        trim = np.flatnonzero(_scc_round(shards, regions))
        if trim.size:
            region[trim] = -1
            components.extend({graph.labels[v]} for v in trim)
        active = np.flatnonzero(region >= 0)
        if not active.size:
            break
        if trim.size:
            regions = _broadcast(shards, region)
        by_region = active[np.argsort(region[active], kind="stable")]
        groups, starts, sizes = np.unique(
            region[by_region], return_index=True, return_counts=True
        )
        pivots = by_region[starts + sizes // 2]
        state = np.zeros(graph.n, dtype=np.uint8)
        state[pivots] = 3
        while True:
            following = _scc_round(shards, regions, state)
            if np.array_equal(state, following):
                break
            state = following
        # Forward-and-backward reachable vertices are exactly the pivot SCC.
        members = np.flatnonzero(state == 3)
        found = {key: set() for key in groups}
        for v in members:
            found[region[v]].add(graph.labels[v])
        components.extend(found.values())
        region[members] = -1
        remaining = region >= 0
        # Distinct reachability classes cannot be strongly connected.
        _, ids = np.unique(
            4 * region[remaining] + state[remaining], return_inverse=True
        )
        region[remaining] = ids
    return iter(components)


def _forest_shards(graph, devices, weight, ignore_nan):
    import cupy as cp

    u, v, w = graph.edges(weight)
    valid = graph.host_cache(
        ("cooperative.mst.edges", weight, ignore_nan),
        lambda: np.flatnonzero((u != v) & ~np.isnan(w)),
        dependency=weight,
    )
    if not ignore_nan and np.isnan(w).any():
        i = int(np.flatnonzero(np.isnan(w))[0])
        raise ValueError(
            f"NaN found as an edge weight on ({graph.labels[u[i]]}, {graph.labels[v[i]]})"
        )
    shards = []
    for device, lo, hi in _chunks(len(valid), devices):
        with cp.cuda.Device(device):

            def copy():
                ids = valid[lo:hi]
                ids = ids[np.argsort(w[ids], kind="stable")]
                return cp.asarray(u[ids]), cp.asarray(v[ids]), cp.asarray(ids)

            data = graph.device_cache(
                device,
                ("cooperative.mst", lo, hi, weight, ignore_nan),
                copy,
                dependency=weight,
            )
            shards.append((device, hi - lo, data))
    return shards


def _candidate_edges(shards, component, component_count):
    import cupy as cp

    pending = []
    for device, count, (u, v, ids) in shards:
        with cp.cuda.Device(device):
            best = cp.full(component_count, count, dtype=cp.uint64)
            _launch(
                "forest_candidates",
                count,
                (u, v, cp.asarray(component), np.int64(count), best),
            )
            pending.append((device, count, ids, best))
    # Boolean compaction synchronizes a stream. Submit all edge shards first.
    choices = []
    for device, count, ids, best in pending:
        with cp.cuda.Device(device):
            choices.append(ids[best[best < count].astype(cp.int64)].get())
    return np.unique(np.concatenate(choices))


def _forest_boruvka(n, u, v, w, shards):
    # A consistently tie-broken lightest crossing edge is safe by the cut
    # property, including when multiple shards propose the same edge.
    parent = np.arange(n, dtype=np.int64)
    forest = []
    while shards:
        selected = _candidate_edges(shards, parent, n)
        if not selected.size:
            break
        ordered = selected[np.lexsort((selected, w[selected]))]
        # Local minima from different devices compete for the *same* cut.
        # Reduce them globally before contracting any of the components.
        endpoints = np.column_stack((parent[u[ordered]], parent[v[ordered]])).ravel()
        _, first = np.unique(endpoints, return_index=True)
        for edge in ordered[np.unique(first // 2)]:
            a, b = u[edge], v[edge]
            while a != parent[a]:
                parent[a] = parent[parent[a]]
                a = parent[a]
            while b != parent[b]:
                parent[b] = parent[parent[b]]
                b = parent[b]
            if a != b:
                parent[max(a, b)] = min(a, b)
                forest.append(edge)
        while not np.array_equal(parent, parent[parent]):
            parent = parent[parent]
    return forest


def _forest_prim(n, u, v, w, shards):
    visited = np.zeros(n, dtype=np.int64)
    forest = []
    roots = iter(range(n))
    while shards and not visited.all():
        selected = (
            _candidate_edges(shards, visited, 2) if forest or visited.any() else ()
        )
        if len(selected):
            edge = min(selected, key=lambda i: (w[i], i))
            visited[u[edge]] = visited[v[edge]] = 1
            forest.append(edge)
        else:
            # Start the next tree after exhausting this connected component.
            visited[next(i for i in roots if not visited[i])] = 1
    return forest


def _mst(graph, devices, weight="weight", algorithm="kruskal", ignore_nan=False):
    from easygraph import EasyGraphNotImplemented

    if graph.directed:
        raise EasyGraphNotImplemented(
            "minimum spanning trees require an undirected graph"
        )
    if algorithm not in {"kruskal", "boruvka", "borůvka", "prim"}:
        raise ValueError(f"{algorithm} is not a valid choice for an algorithm.")
    u, v, w = graph.edges(weight)
    shards = _forest_shards(graph, devices, weight, ignore_nan)
    if algorithm == "prim":
        selected = _forest_prim(graph.n, u, v, w, shards)
    else:
        # With original edge ID as a secondary key, Boruvka contraction
        # selects exactly the same forest as stable Kruskal on these edges.
        selected = _forest_boruvka(graph.n, u, v, w, shards)
        if algorithm == "kruskal":
            selected.sort(key=lambda e: (w[e], e))
    original = graph.original
    result = original.__class__()
    from easygraph.classes.graph import Graph
    from easygraph.functions.path.mst import _populate_mst_tree_fast

    if type(original) is Graph and original.edge_attr_dict_factory is dict:
        adjacency = original.adj
        endpoints = ((graph.labels[u[e]], graph.labels[v[e]]) for e in selected)
        records = ((a, b, adjacency[a][b]) for a, b in endpoints)
        if _populate_mst_tree_fast(result, original, records, edge_data=True):
            return result
        result = Graph()
    if hasattr(original, "_copy_edge_attr_factory_to"):
        original._copy_edge_attr_factory_to(result)
    result.add_nodes_from(graph.labels)
    for edge in selected:
        a, b = graph.labels[u[edge]], graph.labels[v[edge]]
        result.add_edge(a, b, **original[a][b])
    return result


def run(op, graph, devices, **kwargs):
    functions = {"lcc": _clustering, "scc": _scc, "kcore": _kcore, "mst": _mst}
    return functions[op](graph, devices, **kwargs)
