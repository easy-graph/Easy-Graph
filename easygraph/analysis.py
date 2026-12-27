"""Sparse PageRank on simple Python graphs."""

from math import isfinite


class PageRankNotConverged(RuntimeError):
    """The power iteration did not meet its stopping criterion."""


def _transition(adj, index, weight):
    """Build P.T, with zero rows in P for dangling nodes."""
    import numpy as np

    from scipy.sparse import csr_matrix

    n = len(index)
    sizes = np.fromiter((len(adj[u]) for u in index), dtype=np.int64, count=n)
    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(sizes, out=offsets[1:])
    m = int(offsets[-1])
    dtype = np.int32 if max(n, m) < 1 << 31 else np.int64
    columns = np.fromiter(
        (index[v] for u in index for v in adj[u]), dtype=dtype, count=m
    )
    if weight is None:
        data = np.repeat(1.0 / np.maximum(sizes, 1), sizes)
        sinks = sizes == 0
    else:
        data = np.fromiter(
            (a.get(weight, 1) for u in index for a in adj[u].values()),
            dtype=float,
            count=m,
        )
        if not np.isfinite(data).all() or (data < 0).any():
            raise ValueError("PageRank needs finite nonnegative strengths")
        populated = sizes > 0
        starts = offsets[:-1][populated]
        # Scaling first keeps both subnormal values and rows whose sums
        # would otherwise overflow usable. Empty rows stay zero.
        scale = np.zeros(n)
        scale[populated] = np.maximum.reduceat(data, starts)
        sinks = scale == 0
        scale[sinks] = 1
        data /= np.repeat(scale, sizes)
        scale[populated] = np.add.reduceat(data, starts)
        scale[sinks] = 1
        data /= np.repeat(scale, sizes)
    return csr_matrix((data, columns, offsets), shape=(n, n)).T, sinks


def _rank_multiply(matrix, threshold):
    """Sum long incoming rows in blocks without changing the stopping rule.

    Adding thousands of small terms to one scalar can make PageRank on a
    star oscillate above its L1 threshold. Keep ordinary rows untouched.
    Give each block of 64 edges of a high-degree row its own accumulator
    after the original rows, then combine just these partial sums.
    """
    import numpy as np

    from scipy.sparse import csc_matrix

    n = matrix.shape[0]
    if n < 256 or matrix.nnz < 256 or not 0 < threshold <= n * np.finfo(float).eps:
        return matrix.__matmul__
    counts = np.bincount(matrix.indices, minlength=n)
    wide = np.flatnonzero(counts >= 256)
    if not wide.size:
        return matrix.__matmul__
    sizes = counts[wide]
    parts = (sizes + 63) // 64
    starts = np.cumsum(parts) - parts
    # Source columns retain their order. Only the destinations of long
    # rows need remapping. The caller's matrix is left unchanged.
    height = n + int(parts.sum())
    dtype = np.int64 if height >= 1 << 31 else matrix.indices.dtype
    dest = matrix.indices.astype(dtype, copy=True)
    # Chunk the sort even when nearly all incoming edges land on hubs.
    counts.fill(-1)
    counts[wide] = np.arange(len(wide))
    next_slot = 64 * starts
    chunk = 1 << 20
    for left in range(0, len(dest), chunk):
        group = counts[dest[left : left + chunk]]
        positions = np.flatnonzero(group >= 0)
        if not len(positions):
            continue
        if len(wide) > 1:
            ids = group[positions]
            positions = positions[np.argsort(ids, kind="stable")]
            sizes = np.bincount(ids, minlength=len(wide))
        else:
            sizes = np.array([len(positions)], dtype=np.intp)
        origin = np.cumsum(sizes) - sizes
        offsets = np.arange(len(positions)) + np.repeat(next_slot - origin, sizes)
        dest[left + positions] = n + offsets // 64
        next_slot += sizes
    blocked = csc_matrix((matrix.data, dest, matrix.indptr), shape=(height, n))

    def multiply(values):
        result = blocked @ values
        result[wide] = np.add.reduceat(result[n:], starts)
        return result[:n]

    return multiply


def _iteration_policy(n, alpha, max_iter, tol, *, runtime=True):
    """Return (limit, tolerance per vertex, lazy) for CPU and CUDA paths."""
    if not 0 <= alpha <= 1:
        raise ValueError("Require 0 <= alpha <= 1")
    if runtime:
        import os

        if max_iter is None:
            max_iter = os.environ.get("EASYGRAPH_CPU_PR_MAX_ITER")
        if tol is None:
            tol = os.environ.get("EASYGRAPH_CPU_PR_TOL")
    if tol is None:
        # A constant per-node default can stop after one step on a large graph.
        tol = 1e-13 / max(1, n)
    else:
        tol = float(tol)
        if not isfinite(tol) or tol < 0 or (tol == 0 and not runtime):
            raise ValueError("Invalid PageRank tolerance")
    lazy = False
    if max_iter is None:
        # alpha**t <= exp(-t * (1 - alpha)). Close to one, avoid slow
        # oscillation on bipartite graphs by averaging successive iterates.
        cap = 20000
        lazy = cap * (1 - alpha) <= 35 and tol > 0
        max_iter = cap if cap * (1 - alpha) <= 35 else max(250, int(35 / (1 - alpha)))
    elif runtime:
        max_iter = max(1, int(max_iter))
    return max_iter, tol, lazy


def sparse_pagerank(
    graph,
    *,
    alpha=0.85,
    weight=None,
    max_iter=None,
    tol=None,
    personalization=None,
    nstart=None,
    dangling=None,
):
    """Return PageRank scores in graph order using O(nodes + edges) space.

    Each nonzero-strength row distributes its mass in proportion to
    nonnegative edge strengths. Missing strengths default to one. A zero-sum
    row follows the dangling distribution or the teleportation distribution.
    Supply personalization, nstart and dangling as optional mappings from
    node IDs to nonnegative masses. Omitted nodes have zero mass.

    An explicit tol uses the NetworkX criterion (L1 change < len(graph) * tol).
    With tol=None, use a fixed global threshold of 1e-13, independent of size.
    By default the iteration budget grows with damping, up to 20,000 steps.
    At that cap the default solver damps oscillation by averaging successive
    iterates. When alpha is one, a stationary distribution need not be unique.
    Setting max_iter explicitly uses ordinary power iteration for every alpha.
    Raise PageRankNotConverged if the requested accuracy is not reached.
    """
    policy = _iteration_policy(len(graph), alpha, max_iter, tol, runtime=False)
    return _power_iteration(
        graph, alpha, weight, policy, personalization, nstart, dangling, strict=True
    )


def _strict_rank(rows, index, alpha, weight, policy):
    """Run ordinary mapping rows without keeping a conversion across calls."""
    limit, tol, lazy = policy
    if (
        type(rows) is not dict
        or type(alpha) not in (float, int)
        or type(limit) is not int
        or not 0 < limit < 1 << 31
        or (weight is not None and type(weight) is not str)
        or lazy
    ):
        return NotImplemented
    from easygraph.classes._native_graphs import _cpp

    if not hasattr(getattr(_cpp, "_RankView", None), "strict_scores"):
        return NotImplemented
    attr_type = dict
    if weight is not None:
        from easygraph.classes.graph import _CacheAwareEdgeAttrDict

        attr_type = _CacheAwareEdgeAttrDict
    view = _cpp._graph_rank_view(rows, index, weight, attr_type)
    if view is None:
        return NotImplemented
    scores = view.strict_scores(tuple(index), alpha, limit, tol, False)
    if scores is None:
        raise PageRankNotConverged(
            f"PageRank failed to converge within {limit} iterations"
        )
    return scores


def _power_iteration(
    graph,
    alpha,
    weight,
    policy,
    personalization=None,
    nstart=None,
    dangling=None,
    *,
    strict=False,
):
    if graph.is_multigraph():
        raise NotImplementedError("Sparse PageRank requires a simple graph")
    n = len(graph)
    if not n:
        return {}
    max_iter, tol, lazy = policy
    threshold = tol * n
    index = dict(zip(graph, range(n)))
    rows = graph.adj
    if strict and personalization is None and nstart is None and dangling is None:
        scores = _strict_rank(rows, index, alpha, weight, policy)
        if scores is not NotImplemented:
            return scores

    import numpy as np

    transition, sinks = _transition(rows, index, weight)
    multiply = _rank_multiply(transition, threshold)
    del transition

    def distribution(values):
        if values is None:
            return np.full(n, 1.0 / n)
        x = np.fromiter((values.get(u, 0.0) for u in index), dtype=float, count=n)
        if not np.isfinite(x).all() or (x < 0).any():
            raise ValueError("Expected a finite nonnegative probability distribution")
        peak = x.max()
        if peak == 0:
            raise ZeroDivisionError("Expected a positive probability mass")
        x /= peak
        return x / x.sum()

    jump = distribution(personalization)
    lost = jump if dangling is None else distribution(dangling)
    teleport = (1 - alpha) * jump
    scores = distribution(nstart)
    for _ in range(max_iter):
        previous = scores
        scores = multiply(previous)
        scores += previous[sinks].sum() * lost
        scores *= alpha
        scores += teleport
        if threshold > 0 and np.abs(previous - scores).sum() < threshold:
            break
        if lazy:
            scores = (scores + previous) * 0.5
    else:
        if strict:
            raise PageRankNotConverged(
                f"PageRank failed to converge within {max_iter} iterations"
            )
    if not strict:
        # Match the public GPU function, including tol=0 (fixed budget).
        scores /= scores.sum()
    return dict(zip(index, scores.tolist()))
