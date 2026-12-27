"""Check complete core vectors including loops, directed arcs and isolates."""

import argparse
import heapq
import json
import sys

import numpy as np

import easygraph as eg


def independent(n, triples, directed):
    # Peel one minimum-degree vertex at a time. Outgoing and incoming
    # incidences both count. A self loop contributes twice.
    neighbors = [[] for _ in range(n)]
    for a, b in triples:
        if directed or a <= b:
            neighbors[a].append(b)
            neighbors[b].append(a)
    degree = list(map(len, neighbors))
    queue = [(d, i) for i, d in enumerate(degree)]
    heapq.heapify(queue)
    result = np.empty(n, dtype=np.int64)
    current = 0
    while queue:
        d, u = heapq.heappop(queue)
        if d != degree[u]:
            continue
        current = max(current, d)
        result[u] = current
        degree[u] = -1
        for v in neighbors[u]:
            if degree[v] > 0:
                degree[v] -= 1
                heapq.heappush(queue, (degree[v], v))
    assert all(d == -1 for d in degree)
    return result


def cases(n, directed, kind):
    rng = np.random.default_rng(n + int(directed) * 19558)
    if kind.startswith("tier"):
        width = int(kind[4:])
        # On each arm a new vertex crosses the threshold when its
        # predecessor is removed. Keep the center in a dense core.
        order = rng.permutation(n).tolist()
        ring = order[:width]
        p = {(x, ring[(j + k) % width]) for j, x in enumerate(ring) for k in (1, 2, 3)}
        for i in range(width, n):
            p.add((order[i], order[i - width]))
    elif kind == "fan":
        # Separate bipartite components exercise large initial waves
        # followed by successively smaller levels, including loops.
        p = set()
        for i in range(0, n, 257):
            a = min(i + 17, n)
            for u in range(a, min(i + 257, n)):
                p.update((u, v) for v in range(i, a))
        p.update((j, j) for j in range(0, n, 257))
    elif kind == "tree":
        p = {(i, (i - 1) // 2) for i in range(1, n)}
    elif kind == "groups":
        p = set()
        for i in range(0, n, 96):
            size = 1 + (i // 96) % 64
            width = min(size, n - i)
            p.update(
                (a, b) for a in range(i, i + width) for b in range(a + 1, i + width)
            )
            p.update((a, i + (a - i) % width) for a in range(i + width, min(n, i + 96)))
    elif kind == "path":
        p = {(i, i + 1) for i in range(n - 1)}
    elif kind == "hub":
        p = {(0, i) for i in range(n)}
    elif kind == "loop":
        p = {(i, i) for i in range(0, n, 2)}
    elif kind == "random":
        p = set(zip(*rng.integers(0, max(1, n - 1), size=(2, n * 8)).tolist()))
        p.add((0, 0))
    else:
        p = set()
    if not directed:
        p |= {(b, a) for a, b in p}
    x, y = (np.array(sorted(p), dtype="i4").reshape(-1, 2)).T
    ptr = np.cumsum(np.r_[0, np.bincount(x, minlength=n)], dtype="i4")
    col = y.copy()
    oracle = independent(n, p, directed)
    return ptr, col, oracle


def trial(n, directed, kind, devices, compiled):
    ptr, col, ideal = cases(n, directed, kind)
    g = eg.gpu.from_csr(ptr, col, directed=directed)
    result = eg.gpu.run(
        g, ["kcore", "bfs", "kcore"], source=0, cycles=1, output="array"
    )
    operations = [step.operation for step in result.steps]
    assert operations == ["kcore", "bfs", "kcore"]
    for step in (result.steps[0], result.steps[-1]):
        assert step.value.dtype == np.int64
        np.testing.assert_array_equal(step.value, ideal)
        assert tuple(step.devices) == devices and step.backend == "cooperative"
        if compiled:
            assert step.solver in ("compiled_csr", "verified_device_csr"), step
    first = result.steps[0].value
    first[:] = 0
    np.testing.assert_array_equal(result.last("kcore"), ideal)
    raw = eg.gpu.run_csr(ptr, col, "kcore", directed=directed, cycles=1)
    np.testing.assert_array_equal(raw.last("kcore"), ideal)
    if compiled and len(col):
        assert raw.steps[0].solver == "verified_device_csr", raw.steps[0].solver
    words = ["a" + str(a) for a in range(n)]
    G = eg.DiGraph() if directed else eg.Graph()
    G.add_nodes_from(words)
    G.add_edges_from(
        [
            (words[u], words[v])
            for u, v in zip(np.repeat(np.arange(n), np.diff(ptr)), col)
            if directed or u <= v
        ]
    )
    answer = eg.k_core(G)
    assert isinstance(answer, list)
    np.testing.assert_array_equal(answer, ideal)
    used = eg.gpu.last_execution()
    if compiled:
        assert used.get("solver") == "compiled_csr", used.get("solver")
        assert "cupy" not in sys.modules
    G.add_edge(words[-1], words[0])
    if n > 1:
        G.add_edge(words[1], words[0])
    changes = set()
    ids = {key: i for i, key in enumerate(words)}
    for u in G:
        for v in G[u]:
            changes.add((ids[u], ids[v]))
    expected = independent(n, changes, directed)
    np.testing.assert_array_equal(eg.k_core(G), expected)
    return dict(
        n=n,
        m=len(col),
        directed=directed,
        kind=kind,
        devices=devices,
        compiled=compiled,
        solver=result.steps[0].solver,
        raw=raw.steps[0].solver,
        core=int(ideal.max()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=int, nargs="+", required=True)
    parser.add_argument("--cupy", action="store_true")
    parser.add_argument(
        "--waves",
        action="store_true",
        help="Exercise narrow and wide frontiers at successive peeling levels.",
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O for checks")
    if args.cupy:
        import cupy
    ds = tuple(args.devices)
    if not args.cupy and len(ds) != 1:
        parser.error("Select one device for compiled dispatch")
    if not ds or min(ds) < 0 or len(set(ds)) != len(ds):
        parser.error("Select distinct nonnegative logical devices")
    with eg.gpu.use(devices=ds):
        if args.waves:
            sizes = (271, 2027, 4097, 16381)
            kinds = ("tier8", "tier9", "tier129", "fan", "tree", "groups")
        else:
            kinds = ("random", "hub", "path", "loop", "empty")
            sizes = (
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                31,
                32,
                33,
                127,
                128,
                129,
                255,
                256,
                257,
                1023,
                1024,
                1025,
                8193,
            )
        for n in sizes:
            for flag in [False, True]:
                for kind in kinds:
                    print(
                        json.dumps(trial(n, flag, kind, ds, not args.cupy)), flush=True
                    )
