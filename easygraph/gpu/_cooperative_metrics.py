"""Synchronous multi-device graph metrics on versioned EasyGraph views."""

import os
from contextlib import contextmanager
from functools import lru_cache

import numpy as np

from ._cooperative_cuda import (
    UnsupportedInput,
    host_parts as _gather,
    split_rows as _parts,
)


def _host(graph, name, build):
    cache = getattr(graph, "host_cache", None)
    return build() if cache is None else cache(name, build)


@lru_cache(maxsize=None)
def _kernel(name):
    import cupy as cp

    return cp.RawKernel(_CUDA, name)


def _run_rows(kernel, n, args):
    if n:
        _kernel(kernel)(((n + 127) // 128,), (128,), args)


def _pagerank(graph, devices, weight=None, alpha=0.85, tol=None, max_iter=None):
    import cupy as cp

    n = graph.n
    if not n:
        return {}
    limit = max(
        1,
        int(
            os.environ.get("EASYGRAPH_CPU_PR_MAX_ITER", 200)
            if max_iter is None
            else max_iter
        ),
    )
    tol = max(
        0.0,
        float(os.environ.get("EASYGRAPH_CPU_PR_TOL", 1.0e-6) if tol is None else tol),
    )

    def transition():
        out, _, weights = graph.csr(weight)
        incoming, sources, weights_in = graph.csr(weight, reverse=True)
        if not np.isfinite(weights).all() or (weights < 0).any():
            raise UnsupportedInput(
                "PageRank needs finite, nonnegative GPU edge weights"
            )
        starts = out[:-1]
        nonempty = starts < out[1:]
        sums = np.zeros(n)
        sums[nonempty] = np.add.reduceat(weights, starts[nonempty])
        valid = sums > 1.0e-15
        factor = np.divide(1.0, sums, out=np.zeros_like(sums), where=valid)
        return incoming, sources, weights_in * factor[sources], ~valid

    offsets, sources, probs, dangling = _host(graph, ("pr", weight), transition)
    ranks = np.full(n, 1.0 / n)
    layouts = []
    for d, lo, hi in _parts(n, devices):
        start, stop = offsets[lo], offsets[hi]

        def upload():
            return (
                cp.asarray(offsets[lo : hi + 1] - start),
                cp.asarray(sources[start:stop]),
                cp.asarray(probs[start:stop]),
            )

        with cp.cuda.Device(d):
            data = graph.device_cache(d, ("pr", lo, hi, weight), upload)
            layouts.append((d, hi - lo, data, cp.empty(hi - lo, dtype=cp.float64)))

    if len(layouts) == 1:
        d, count, data, output = layouts[0]
        with cp.cuda.Device(d):
            previous = cp.asarray(ranks)
            dangling_mask = graph.device_cache(
                d,
                ("pr-dangling", weight),
                lambda: cp.asarray(dangling, dtype=cp.float64),
            )
            has_dangling = bool(dangling.any())
            zero = cp.zeros((), dtype=np.float64)
            for _ in range(limit):
                dangling_sum = cp.dot(previous, dangling_mask) if has_dangling else zero
                _run_rows(
                    "rank_step",
                    count,
                    (
                        *data,
                        previous,
                        output,
                        dangling_sum,
                        np.float64(alpha),
                        np.int64(n),
                        np.int64(count),
                    ),
                )
                error = float(cp.abs(output - previous).sum().get())
                previous, output = output, previous
                if error < tol * n:
                    break
            ranks = previous.get()
    else:
        for _ in range(limit):
            mass = np.sum(ranks[dangling])
            pieces = []
            for d, count, data, output in layouts:
                with cp.cuda.Device(d):
                    _run_rows(
                        "rank_step",
                        count,
                        (
                            *data,
                            cp.asarray(ranks),
                            output,
                            cp.asarray(mass),
                            np.float64(alpha),
                            np.int64(n),
                            np.int64(count),
                        ),
                    )
                pieces.append((d, output))
            new = np.concatenate(_gather(pieces))
            error = np.abs(new - ranks).sum()
            ranks = new
            if error < tol * n:
                break
    norm = ranks.sum()
    if norm <= 0.0:
        ranks.fill(1.0 / n)
    else:
        ranks /= norm
    return dict(zip(graph.labels, map(float, ranks)))


def _wcc(graph, devices):
    import cupy as cp

    n = graph.n
    if n > np.iinfo(np.int32).max:
        raise UnsupportedInput("WCC GPU parent indices exceed int32")
    u, v, _ = graph.edges()
    if not len(u):
        return iter([{k} for k in graph.labels])
    partial = []
    for d, lo, hi in _parts(len(u), devices):
        with cp.cuda.Device(d):
            left, right = graph.device_cache(
                d,
                ("wcc-edges", lo, hi),
                lambda: (
                    cp.asarray(u[lo:hi], dtype=np.int32),
                    cp.asarray(v[lo:hi], dtype=np.int32),
                ),
            )
            tree = cp.arange(n, dtype=np.int32)
            _run_rows("connect", hi - lo, (tree, left, right, np.int64(hi - lo)))
            _run_rows("flatten", n, (tree, np.int64(n)))
            partial.append((d, tree))

    device, combined = partial[0]
    if len(partial) > 1:
        with cp.cuda.Device(device):
            keys = cp.arange(n, dtype=np.int32)
        for other, values in partial[1:]:
            with cp.cuda.Device(other):
                host_values = values.get()
            with cp.cuda.Device(device):
                _run_rows(
                    "connect", n, (combined, keys, cp.asarray(host_values), np.int64(n))
                )
        with cp.cuda.Device(device):
            _run_rows("flatten", n, (combined, np.int64(n)))
    with cp.cuda.Device(device):
        identifiers = combined.get()
    groups = {}
    for label, component in zip(graph.labels, identifiers):
        groups.setdefault(int(component), set()).add(label)
    return iter(groups.values())


def _mutual_view(graph, weight):
    from scipy.sparse import csr_matrix

    offset, indices, values = graph.csr(weight)
    if not np.isfinite(values).all() or (values < 0).any():
        raise UnsupportedInput(
            "Structural-hole GPU weights must be finite and nonnegative"
        )
    u, v, _ = graph.edges(weight)
    if (u == v).any() or (values == 0.0).any():
        raise UnsupportedInput(
            "Self-loop and zero-strength structural-hole queries use the public reference"
        )
    weighted = csr_matrix((values, indices, offset), shape=(graph.n, graph.n))
    mutual = (weighted + weighted.T).tocsr()
    mutual.sort_indices()
    counts = np.diff(mutual.indptr)
    nonempty = counts != 0
    strengths = np.zeros(graph.n)
    maxima = np.zeros(graph.n)
    starts = mutual.indptr[:-1][nonempty]
    strengths[nonempty] = np.add.reduceat(mutual.data, starts)
    maxima[nonempty] = np.maximum.reduceat(mutual.data, starts)
    degree = strengths if graph.directed else strengths * 0.5
    return (
        mutual.indptr.astype(np.int64),
        mutual.indices.astype(np.int64),
        mutual.data,
        strengths,
        maxima,
        degree,
        np.diff(offset) == 0,
    )


_EGO = ("effective_size", "efficiency", "constraint", "hierarchy")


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
            nodes=ids.tolist(),
            return_diagnostics=True,
            output_format="dense",
        )
        values = np.array(data["values_dense"], dtype=float, copy=True)
        if not graph.directed and op == "efficiency":
            # Two opposite arcs in the native encoding give each edge twice its
            # original contribution to the unweighted degree.
            values *= 2.0
        if graph.directed and op != "hierarchy":
            values[offsets[ids] == offsets[ids + 1]] = np.nan
        return dict(zip(selected, map(float, values)))


def _ego(op, graph, devices, nodes=None, weight=None):
    import cupy as cp

    selected = tuple(graph.labels if nodes is None else dict.fromkeys(nodes))
    ids = np.fromiter(
        (graph.index[x] for x in selected), dtype=np.int64, count=len(selected)
    )
    fused = op == "ego_metrics"
    if not len(ids):
        return {name: {} for name in _EGO} if fused else {}
    if weight is None and not fused:
        result = _native_ego(op, graph, devices, selected, ids)
        if result is not None:
            return result
    host = _host(graph, ("mutual", weight), lambda: _mutual_view(graph, weight))
    pieces = []
    for d, lo, hi in _parts(len(ids), devices):
        with cp.cuda.Device(d):
            data = graph.device_cache(
                d, ("mutual", weight), lambda: tuple(cp.asarray(x) for x in host)
            )
            output = cp.empty((4, hi - lo) if fused else hi - lo, dtype=np.float64)
            _run_rows(
                "ego",
                hi - lo,
                (
                    *data,
                    cp.asarray(ids[lo:hi]),
                    output,
                    np.int64(hi - lo),
                    np.int32(4 if fused else _EGO.index(op)),
                ),
            )
            pieces.append((d, output))
    values = np.concatenate(_gather(pieces), axis=-1)
    if fused:
        return {
            name: dict(zip(selected, map(float, row)))
            for name, row in zip(_EGO, values)
        }
    return dict(zip(selected, map(float, values)))


def ego_metrics(graph, devices, nodes=None, weight=None):
    """Compute four structural-hole metrics in one traversal of each ego network."""
    return _ego("ego_metrics", graph, devices, nodes=nodes, weight=weight)


def _native_centrality(op, graph, devices, sources, weight, normalized, endpoints):
    """Use the existing source-sharded CUDA implementation when it is installed."""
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
        if (u == v).any():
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
        return np.asarray(data["values_dense"], dtype=np.float64).tolist()


def _centrality(
    op, graph, devices, weight=None, sources=None, normalized=True, endpoints=False
):
    import cupy as cp

    n = graph.n
    chosen = None if sources is None else [graph.index[s] for s in sources]
    num_sources = n if chosen is None else len(chosen)
    if not num_sources:
        return [0.0] * n if op == "bc" else []
    offsets, indices, weights = graph.csr(weight)
    if weight is not None and (
        (weights <= 0).any() or not np.all(np.isfinite(weights))
    ):
        raise UnsupportedInput(
            "Weighted GPU centrality requires positive finite distances"
        )
    native = _native_centrality(
        op, graph, devices, chosen, weight, normalized, endpoints
    )
    if native is not None:
        return native

    # A CuPy-only install splits sources across devices. A block expands each
    # unweighted frontier in parallel. Positive weighted paths use a per-source
    # Dijkstra heap. Bound total scratch across devices rather than allocating
    # an n by n result matrix.
    ids = None if chosen is None else np.asarray(chosen, dtype=np.int64)
    parallel_frontier = weight is None and n < np.iinfo(np.int32).max
    if parallel_frontier:
        row_bytes = n * 24 if op == "bc" else n * 4 + ((n + 31) // 32) * 4
    else:
        row_bytes = n * 48
    # Keep the same aggregate workspace ceiling and its per-device granularity.
    # Reuse the memory saved per source for more concurrent frontier blocks.
    reference_stride = (28 if op == "bc" else 12) if parallel_frontier else 48
    reference_row = n * reference_stride
    reference_cap = max(1, min(512, (8 << 20) // (len(devices) * reference_row)))
    partials = []
    for d, lo, hi in _parts(num_sources, devices):
        with cp.cuda.Device(d):
            data = graph.device_cache(
                d,
                ("centrality", weight),
                lambda: tuple(cp.asarray(x) for x in (offsets, indices, weights)),
            )
            aggregate = cp.zeros(n) if op == "bc" else cp.empty(1)
            source_count = hi - lo
            reference_batch = min(reference_cap, source_count)
            budget = reference_batch * reference_row
            batch = min(512, source_count, max(1, budget // row_bytes))
            # Upload caller-specified IDs once when they fit alongside the rows.
            # Very long lists retain bounded batches. Contiguous IDs need no upload.
            uploaded = None
            if ids is not None:
                budget += reference_batch * ids.itemsize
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
                delta = cp.empty(bc_shape)
                state = (distances, order, sigma, delta)
            else:
                state = (
                    cp.empty(shape),
                    cp.empty(shape),
                    cp.empty(shape),
                    cp.empty(shape, dtype=np.int64),
                    cp.empty(shape, dtype=np.int64),
                    cp.empty(shape, dtype=np.int64),
                )
            cs = cp.empty(hi - lo) if op == "closeness" else cp.empty(1)
            reuse_rows = parallel_frontier and (ids is None or uploaded is not None)
            group = source_count if reuse_rows else batch
            for begin in range(lo, hi, group):
                end = min(hi, begin + group)
                if ids is None:
                    selected = np.uint64(0)  # CUDA derives the ID from the source offset.
                elif uploaded is not None:
                    selected = uploaded[begin - lo : end - lo]
                else:
                    selected = cp.asarray(ids[begin:end])
                scores = cs[begin - lo : end - lo] if op == "closeness" else cs
                if parallel_frontier:
                    _kernel("centrality_frontier")(
                        (min(batch, end - begin),),
                        (128,),
                        (
                            *data[:2],
                            selected,
                            np.int64(begin),
                            *state,
                            aggregate,
                            scores,
                            np.int32(n),
                            np.int64(end - begin),
                            np.int32(op == "bc"),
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
                            np.int64(begin),
                            *state,
                            aggregate,
                            scores,
                            np.int64(n),
                            np.int64(end - begin),
                            np.int32(op == "bc"),
                            np.int32(endpoints),
                            np.int32(weight is not None),
                        ),
                    )
            partials.append((d, (aggregate if op == "bc" else cs)))
    parts = _gather(partials)
    if op == "closeness":
        return np.concatenate(parts).tolist()
    total = np.sum(parts, axis=0)
    if normalized and n > (1 if endpoints else 2):
        total /= n * (n - 1) if endpoints else (n - 1) * (n - 2)
    elif not normalized and not graph.directed:
        total *= 0.5
    return total.tolist()


def run(op, graph, devices, **kw):
    kw.pop("n_workers", None)
    if op == "pr":
        return _pagerank(graph, devices, **kw)
    if op == "wcc":
        return _wcc(graph, devices)
    if op in _EGO or op == "ego_metrics":
        return _ego(op, graph, devices, **kw)
    return _centrality(op, graph, devices, **kw)


_CUDA = r"""
extern "C" __global__ void rank_step(const long long* offsets, const long long* src,
    const double* probability, const double* previous, double* next, const double* dangling,
    double alpha, long long n, long long rows) {
    long long i = (long long)blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= rows) return;
    double total = 0.;
    for (long long j=offsets[i]; j<offsets[i+1]; ++j)
        total += previous[src[j]] * probability[j];
    next[i] = (1.-alpha + alpha*dangling[0]) / (double)n + alpha*total;
}

__device__ int root_of(int* parent, int v) {
    int p;
    while ((p = atomicAdd(parent+v, 0)) != v) v = p;
    return v;
}
extern "C" __global__ void connect(int* parent, const int* left, const int* right, long long edges) {
    long long i = (long long)blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= edges) return;
    int u = left[i], v = right[i];
    while (true) {
        u = root_of(parent, u); v = root_of(parent, v);
        if (u == v) return;
        int high = max(u,v), low = min(u,v);
        if (atomicCAS(parent+high, high, low) == high) return;
    }
}
extern "C" __global__ void flatten(int* parent, long long n) {
    long long i = (long long)blockDim.x*blockIdx.x + threadIdx.x;
    if (i < n) atomicExch(parent+i, root_of(parent, (int)i));
}

extern "C" __global__ void ego(const long long* offset, const long long* alters,
    const double* mutual, const double* strength, const double* maximum, const double* degree,
    const bool* no_outgoing, const long long* selected, double* out, long long rows, int metric) {
    long long i = (long long)blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= rows) return;
    long long v = selected[i], begin = offset[v], end = offset[v+1], count = end-begin;
    bool fused = metric == 4;
    if (!count || (!fused && no_outgoing[v] && metric != 3)) {
        if (fused) {
            out[i]=out[rows+i]=out[2*rows+i]=nan(""); out[3*rows+i]=0.;
        } else out[i] = metric == 3 ? 0. : nan("");
        return;
    }
    if (metric == 3 && count <= 1) { out[i] = 0.; return; }
    double effective=0., constraint=0., weighted_log=0.;
    for (long long j=begin; j<end; ++j) {
        long long u = alters[j], a = begin, b = offset[u], stop = offset[u+1];
        double redundancy = 0., indirect = 0.;
        while (a < end && b < stop) {
            long long l = alters[a], r = alters[b];
            if (l < r) { ++a; continue; }
            if (r < l) { ++b; continue; }
            double product = mutual[a]*mutual[b];
            // Ego size uses max-normalized ties of the other endpoint;
            // constraint follows the tie from the common neighbor to it.
            if (metric < 2 || fused) redundancy += product / maximum[u];
            if (metric >= 2) indirect += product / strength[l];
            ++a; ++b;
        }
        if (metric < 2 || fused) effective += 1. - redundancy / strength[v];
        if (metric >= 2) {
            double fraction = (mutual[j] + indirect) / strength[v];
            double c = fraction*fraction;
            constraint += c;
            if (metric >= 3 && c > 0.) weighted_log += c*log(c);
        }
    }
    double h = 0.;
    if (metric >= 3 && count > 1 && constraint > 0.)
        h = (weighted_log/constraint - log(constraint) + log((double)count)) / log((double)count);
    if (fused) {
        out[i] = no_outgoing[v] ? nan("") : effective;
        out[rows+i] = no_outgoing[v] ? nan("") : effective/degree[v];
        out[2*rows+i] = no_outgoing[v] ? nan("") : constraint;
        out[3*rows+i] = h;
    } else if (metric == 0) out[i] = effective;
    else if (metric == 1) out[i] = effective/degree[v];
    else if (metric == 2) out[i] = constraint;
    else out[i] = h;
}

// One block owns one source. Only reachability, distances and the current
// frontier are needed for closeness. Brandes also records the shortest-path
// multiplicities and reverses the same level order to accumulate dependencies.
__device__ void frontier_source(const long long* offsets, const long long* cols,
    int source, int* dist, long long width, int* order, double* sigma, double* delta,
    double* scores, double* closeness, int n, int bc, int endpoints) {
    int lane=threadIdx.x;
    __shared__ int start, stop, size, depth;
    __shared__ long long distance_sum;
    __shared__ int level_begin[64];
    for (long long v=lane; v<width; v+=blockDim.x) {
        dist[v]=bc ? -1 : 0;
        if (bc) sigma[v]=0.;
    }
    __syncthreads();
    if (lane==0) {
        start=0; stop=size=1; depth=0; distance_sum=0;
        order[0]=source;
        if (bc) { level_begin[0]=0; dist[source]=0; sigma[source]=1.; }
        else ((unsigned*)dist)[source>>5] = 1u << (source&31);
    }
    __syncthreads();
    while (start<stop) {
        for (int i=start+lane; i<stop; i+=blockDim.x) {
            int v=order[i];
            for (long long j=offsets[v]; j<offsets[v+1]; ++j) {
                int w=(int)cols[j];
                bool first;
                if (bc) {
                    int old=atomicCAS(dist+w,-1,depth+1);
                    first=old==-1;
                    if (first || old==depth+1) atomicAdd(sigma+w,sigma[v]);
                } else {
                    unsigned mask=1u << (w&31);
                    first=!(atomicOr(((unsigned*)dist)+(w>>5),mask)&mask);
                }
                if (first) order[atomicAdd(&size,1)]=w;
            }
        }
        __syncthreads();
        if (lane==0) {
            start=stop; stop=size;
            if (start<stop) { ++depth; if (bc && depth<64) level_begin[depth]=start; distance_sum+=(long long)(stop-start)*depth; }
        }
        __syncthreads();
    }
    if (!bc) {
        if (lane==0) *closeness=(distance_sum>0 && n>1) ?
            (double)(size-1)*(size-1)/((double)(n-1)*distance_sum) : 0.;
        return;
    }
    if (lane==0 && endpoints) atomicAdd(scores+source, (double)(size-1));
    // Small-diameter graphs keep all layer starts in shared memory. For a
    // deeper graph, the BFS queue is ordered by distance, including ties.
    for (int level=depth; level>=0; --level) {
        int first, last;
        if (depth<64) {
            first=level_begin[level];
            last=(level==depth) ? size : level_begin[level+1];
        } else {
            if (lane==0) {
                stop=(level==depth) ? size : start;
                int lo=0, hi=stop;
                if (level<64) lo=level_begin[level];
                else if (stop<=1 || dist[order[stop-2]]<level) lo=stop-1;
                else while (lo<hi) {
                    int mid=lo+(hi-lo)/2;
                    if (dist[order[mid]]<level) lo=mid+1;
                    else hi=mid;
                }
                start=lo;
            }
            __syncthreads();
            first=start; last=stop;
        }
        for (int i=first+lane; i<last; i+=blockDim.x) {
            int v=order[i];
            double contribution=0.;
            for (long long j=offsets[v]; j<offsets[v+1]; ++j) {
                int w=(int)cols[j];
                if (dist[w]==level+1) contribution+=sigma[v]/sigma[w]*(1.+delta[w]);
            }
            delta[v]=contribution;
            if (v!=source) atomicAdd(scores+v, contribution+endpoints);
        }
        __syncthreads();
    }
}

extern "C" __global__ void centrality_frontier(const long long* offsets,
    const long long* cols, const long long* sources, long long source_begin,
    int* all_dist, int* all_order, double* all_sigma, double* all_delta,
    double* scores, double* closeness, int n, long long num_sources, int bc, int endpoints) {
    long long slot=blockIdx.x;
    long long width=bc ? n : (n+31LL)/32;
    for (long long i=slot; i<num_sources; i+=gridDim.x) {
        int source=(int)(sources ? sources[i] : source_begin+i);
        frontier_source(offsets, cols, source, all_dist+slot*width, width,
            all_order+slot*n, bc ? all_sigma+slot*n : all_sigma,
            bc ? all_delta+slot*n : all_delta, scores, bc ? closeness : closeness+i,
            n, bc, endpoints);
        __syncthreads();
    }
}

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
    if (!bc) {
        double reached=(double)tail-1.;
        closeness[t] = distance_sum>0. && n>1 ? reached*reached/((n-1.)*distance_sum) : 0.;
        return;
    }
    if (endpoints) atomicAdd(scores+source,(double)(tail-1));
    for (long long k=tail; k>0; --k) {
        long long v=order[k-1];
        double sum=0.;
        for (long long j=offsets[v]; j<offsets[v+1]; ++j) {
            long long w=cols[j];
            if (d[v]+(weighted ? weights[j] : 1.) == d[w])
                sum += sigma[v] / sigma[w] * (1.+delta[w]);
        }
        delta[v]=sum;
        if (v != source) atomicAdd(scores+v,sum + endpoints);
    }
}
"""
