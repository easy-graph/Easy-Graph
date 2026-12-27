"""Exercise large, disconnected, dense, and zero-weight device snapshots.

Use only assigned CUDA device IDs. Requires a CUDA build and SciPy.
"""

if not __debug__:
    raise RuntimeError("Verification requires assertions (no -O or PYTHONOPTIMIZE)")

import argparse
import json

import cpp_easygraph as cpp
import numpy as np

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.csgraph import dijkstra


def array_results(r, c, w, s):
    n = len(r) - 1
    graph = csr_matrix((w, c, r), shape=(n, n))
    _, labels = connected_components(graph, directed=True, connection="weak")
    roots = np.full(n, n, dtype=np.int32)
    np.minimum.at(roots, labels, np.arange(n))
    bfs = dijkstra(graph, indices=s, unweighted=True)
    bfs[np.isinf(bfs)] = -1
    return (roots[labels], bfs.astype(np.int32), dijkstra(graph, indices=s))


def compare(d, r, c, w, directed, s, expected, incoming):
    handle = cpp._compact_snapshot(d, r, c, w, incoming, directed)
    for op, value in zip(("wcc", "bfs", "sssp"), expected):
        out, _ = handle.query(op, s, op == "sssp")
        np.testing.assert_array_equal(out, value)
    hops, _ = handle.query("sssp", s, False)
    np.testing.assert_array_equal(hops, np.where(expected[1] < 0, np.inf, expected[1]))
    return handle


def ring(d):
    # Rows have partners across the boundary and are large enough to use
    # the stable transpose if there is space. One edit removes a partner.
    n = 32771
    delta = np.r_[-16:0, 1:17].astype(np.int32)
    c = (np.arange(n, dtype=np.int32)[:, None] + delta) % n
    c.sort(axis=1)
    c = c.ravel()
    r = 32 * np.arange(n + 1, dtype=np.int32)
    w = np.full(len(c), 3, dtype=np.uint8)
    for costs in [w, None]:
        valid = cpp._compact_snapshot(d, r, c, costs, False, False)
        out, _ = valid.query("bfs", 0)
        i = np.arange(n)
        np.testing.assert_array_equal(out, (np.minimum(i, n - i) + 15) // 16)
        # Mutate an arc or a reverse weight but leave rows in range, sorted,
        # the same length and with equal upper and lower triangle counts.
        item, k = (c, 15) if costs is None else (w, 0)
        item[k] += 1
        try:
            cpp._compact_snapshot(d, r, c, costs, False, False)
        except ValueError as exc:
            assert (
                "matching reverse weights" if costs is not None else "symmetric rows"
            ) in str(exc)
        else:
            raise AssertionError("Accepted a missing arc or different reverse cost")
        finally:
            item[k] -= 1
    return len(c)


def branching(d, rng):
    # The tree has a long chain of small subtrees, four disconnected
    # groups and explicit zero lengths, plus a partial final warp.
    n = 65539
    u = np.arange(4, n, dtype=np.int32)
    parent = ((u // 4 - 1) // 2) * 4 + u % 4
    a, b = np.r_[u, parent], np.r_[parent, u]
    w0 = rng.integers(0, 256, size=len(u), dtype=np.uint8)
    G = csr_matrix((np.r_[w0, w0], (a, b)), shape=(n, n))
    G.sort_indices()
    r, c, w = G.indptr, G.indices, G.data
    for cost in (w, w % 17, np.zeros_like(w)):
        expected = array_results(r, c, cost, 2)
        compare(d, r, c, cost, False, 2, expected, False)
    return len(c)


def spread(d, rng):
    # Interleaved disconnected components. Every row crosses a graph
    # midpoint. A hub and most of its neighbors span multiple row tiles.
    n = (1 << 19) + 4
    a = np.arange(n, dtype=np.int32)
    group = n // 2
    indices = np.array(
        [0, 1, 2, 3, 4, group // 2, group - 2, group - 1], dtype=np.int32
    )
    neighbors = 2 * indices + (a % 2)[:, None]
    prefix = np.r_[a[::2], a[1::2]]
    c = np.r_[prefix, neighbors[2:].ravel()]
    r = np.r_[0, group, n + np.arange(n - 1, dtype=np.int32) * len(indices)].astype(
        np.int32
    )
    w = rng.integers(0, 256, size=len(c), dtype=np.uint8)
    expected = array_results(r, c, w, 1)
    for incoming in (False, True):
        compare(d, r, c, w, True, 1, expected, incoming)
    return len(c)


def crowded(d):
    # Trigger bounded queues and overflowing buckets, then change the
    # admission bound in both directions. No O(m) reference graph needed.
    n = 1 << 19
    r = np.arange(n + 1, dtype=np.int32) * 96 + (n - 1 - 96)
    r[0] = 0
    c = np.empty(int(r[-1]), dtype=np.int32)
    c[: n - 1] = np.arange(1, n, dtype=np.int32)
    c[n - 1 :].reshape(-1, 96)[:] = np.arange(1, 97, dtype=np.int32)
    w = np.full(len(c), 16, dtype=np.uint8)
    w[: n - 1] = np.arange(n - 1, dtype=np.int32) % 2 + 1
    expected = np.r_[0.0, w[: n - 1]]
    view = cpp._compact_snapshot(d, r, c, w, False, True)
    before, _ = view.query("sssp", 0, True)
    np.testing.assert_array_equal(before, expected)
    view._update_costs(
        np.array([0, 1], dtype=np.int32), np.array([0, 23], dtype=np.uint8)
    )
    changed, _ = view.query("sssp", 0, True)
    patch = expected.copy()
    patch[1:3] = [0.0, 16.0]
    np.testing.assert_array_equal(changed, patch)
    view._update_costs(None, w)
    restored, _ = view.query("sssp", 0, True)
    np.testing.assert_array_equal(restored, expected)
    np.testing.assert_array_equal(before, expected)
    return len(c)


def retained(d):
    """Only idle return storage may be recycled, even across dtype changes."""
    import gc

    n = (1 << 21) + 3
    r = np.arange(n + 1, dtype=np.int32)
    c = np.arange(n, dtype=np.int32)
    layout = cpp._compact_snapshot(d, r, c, None, False, True)
    left, _ = layout.query("bfs", 0)
    assert left[0] == 0 and np.all(left[1:] == -1)
    tail = left[::2]
    del left
    gc.collect()
    for j in range(8):
        result, _ = layout.query("sssp" if j % 2 else "bfs", 2 * j + 1)
        assert not np.shares_memory(result, tail)
        assert result[2 * j + 1] == 0
        assert np.count_nonzero(np.isinf(result) if j % 2 else result == -1) == n - 1
        assert tail[0] == 0 and np.all(tail[1:] == -1)
    saved = result[1:]
    del layout, result
    gc.collect()
    assert tail[0] == 0 and np.all(tail[1:] == -1)
    assert saved[14] == 0 and np.isinf(saved[0])
    return len(c)


def grouped_rank(d):
    """Project a million scores, then verify the exact 64-state quotient."""
    groups, width = 64, 1 << 14
    n = groups * width
    transition = np.zeros((groups, groups), dtype=np.float64)
    ranges = []
    r = np.zeros(n + 1, dtype=np.int32)
    for i in range(groups):
        size = 0 if i == 13 else 16 + i % 9
        targets = np.sort((i * 7 + 3 + 13 * np.arange(size, dtype=np.int32)) % groups)
        transition[i] = 1.0 / groups if not size else 0.0
        if size:
            transition[i, targets] = 1.0 / size
        r[1 + i * width : 1 + (i + 1) * width] = size
        ranges.append(targets)
    r.cumsum(out=r)
    c = np.empty(r[-1], dtype=np.int32)
    for group, targets in enumerate(ranges):
        block = c[r[group * width] : r[(group + 1) * width]]
        block.reshape(width, len(targets))[:] = (
            width * targets + np.arange(width, dtype=np.int32)[:, None]
        )
    handle = cpp._compact_snapshot(d, r, c, None, True, True)
    alpha = 0.85
    rhs = np.full(groups, (1 - alpha) / groups)
    reference = np.linalg.solve(np.identity(groups) - alpha * transition.T, rhs)
    for mixed in [False, True]:
        rank, steps, preliminary = handle._rank_steps(alpha, 1e-6, 1000, mixed)
        assert 0 <= preliminary < steps <= 1000
        if not mixed:
            assert preliminary == 0
        assert rank.min() >= 0 and abs(rank.sum() - 1.0) < 1e-10
        values = rank.reshape(groups, width)
        assert np.max(np.ptp(values, axis=1)) < 1e-12
        scores = values.sum(axis=1)
        assert np.abs(scores - reference).sum() < 1e-6 / (1 - alpha)
        assert np.abs(rhs + alpha * (scores @ transition) - scores).sum() < 1e-6
    two, steps, preliminary = handle._rank_steps(alpha, 0.0, 2, True)
    value = np.full(groups, 1.0 / groups)
    for _ in range(2):
        value = rhs + alpha * (value @ transition)
    assert steps == 2 and preliminary == 0
    assert np.abs(two.reshape(groups, width).sum(axis=1) - value).sum() < 1e-12
    return len(c)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices", nargs="+", type=int, required=True)
    args = p.parse_args()
    for device in args.devices:
        rng = np.random.default_rng(749 + device)
        for name, run in (
            ("grouped_rank", grouped_rank),
            ("retained", retained),
            ("ring", ring),
            ("branching", branching),
            ("spread", spread),
            ("crowded", crowded),
        ):
            count = run(device, rng) if name in ("branching", "spread") else run(device)
            print(
                json.dumps({"device": device, "case": name, "arcs": count}), flush=True
            )


if __name__ == "__main__":
    main()
