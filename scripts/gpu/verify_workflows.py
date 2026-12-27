"""Validate public native W1/W2/W3, labels, CSR and real retained bytes.

Run this against the installed CUDA wheel on allocated idle devices. The graph
and independent dense oracles fit in memory. No data files are downloaded.
"""

import argparse
import json

import numpy as np

import easygraph as eg


# One cycle in public result order: graph, operation, native solver.
_CYCLE = {
    "w1": ((0, "pr", "pr"), (0, "wcc", "wcc"), (0, "bfs", "bfs"), (0, "sssp", "sssp")),
    "w2": (
        (0, "bfs", "bfs"),
        (0, "sssp", "sssp"),
        (1, "bfs", "bfs"),
        (0, "sssp", "sssp"),
    ),
    "w3": tuple((i, op, op) for i in (0, 1, 2, 0, 1, 2) for op in ("bfs", "sssp")),
    "custom": ((0, "pr", "weighted_pr"), (0, "sssp", "bfs"), (0, "wcc", "wcc")),
}


def require(ok, detail):
    if not ok:
        raise AssertionError(detail)


def case(directed, compact, shift=0):
    n = 8
    # Two separate components plus an isolate, a loop, a sink, zero and
    # fractional edge costs. Topology and weight are distinct even for zero.
    adj = np.full((n, n), np.inf)
    edges = [
        (0, 1, 2.5),
        (0, 2, 8),
        (1, 2, 1),
        (1, 3, 4),
        (2, 0, 0),
        (2, 3, 2),
        (3, 3, 1),
        (4, 5, 3),
        (5, 6, 5),
    ]
    for a, b, w in edges:
        u = (a + shift) % n
        v = (b + shift) % n
        if not directed and np.isfinite(adj[u, v]):
            continue
        adj[u, v] = w
        if not directed:
            adj[v, u] = w
    r, c = np.nonzero(np.isfinite(adj))
    if compact:
        ptr = np.r_[0, np.cumsum(np.bincount(r, minlength=n))]
        g = eg.gpu.from_csr(ptr, c, adj[r, c], directed=directed)
    else:
        g = eg.DiGraph() if directed else eg.Graph()
        labels = [f"id {i*7+1}" for i in range(n)]
        g.add_nodes_from(labels)
        g.add_weighted_edges_from(
            [(labels[i], labels[j], float(adj[i, j])) for i, j in zip(r, c)]
        )
        require(list(g) == labels, "label order")
    return g, adj


def oracle(adj, kind, source=0, alpha=0.85):
    n = len(adj)
    exists = np.isfinite(adj)
    if kind in ("pr", "weighted_pr"):
        p = exists.astype(float) if kind == "pr" else np.where(exists, adj, 0.0)
        p[p.sum(axis=1) == 0, :] = 1
        p /= p.sum(axis=1, keepdims=True)
        return np.linalg.solve(np.eye(n) - alpha * p.T, np.full(n, (1 - alpha) / n))
    if kind == "wcc":
        exists = exists | exists.T
    x = adj.copy() if kind == "sssp" else np.where(exists, 1.0, np.inf)
    np.fill_diagonal(x, 0.0)
    for pivot in range(n):
        x = np.minimum(x, x[:, pivot, None] + x[pivot, None, :])
    if kind == "wcc":
        return np.isfinite(x).argmax(axis=1)
    if kind == "bfs":
        return np.where(np.isfinite(x[source]), x[source], -1).astype(np.int32)
    return x[source][None, :]


def check_step(key, index, step, pairs, compact):
    pattern = _CYCLE[key]
    cycle, position = divmod(index, len(pattern))
    j, op, solver = pattern[position]
    require(
        (step.cycle, step.graph_index, step.operation, step.solver)
        == (cycle, j, op, solver),
        (key, index, step, pattern[position]),
    )
    g, adj = pairs[j]
    if key == "w2" and position == 1:
        # The last assignment wins before the first weighted path each cycle.
        v = cycle + 1
        adj[0, v] = (1.25, 0.5)[cycle]
        if not g.is_directed():
            adj[v, 0] = adj[0, v]
    source = 0
    alpha = 0.72 if key == "custom" else 0.85
    value = step.value
    expected = oracle(adj, solver, source, alpha)
    if op == "sssp" and solver == "bfs":
        expected = np.where(expected >= 0, expected, np.inf)[None, :]
    if compact:
        require(isinstance(value, np.ndarray), type(value))
        require(
            value.dtype == (np.int32 if op in ("bfs", "wcc") else np.float64),
            (value.dtype, op),
        )
        require(value.shape == expected.shape, (value.shape, expected.shape))
    else:
        labels = list(g)
        if op == "wcc":
            groups = {
                frozenset(labels[i] for i in np.flatnonzero(expected == root))
                for root in np.unique(expected)
            }
            require(
                {frozenset(group) for group in value} == groups
                and len(groups) == len(value),
                (value, groups),
            )
            return
        if op == "sssp":
            require(list(value) == [labels[source]], value)
            value = value[labels[source]]
            expected = expected[0]
        present = {u for u, x in zip(labels, expected) if np.isfinite(x) and x >= 0}
        require(set(value) == present, (value, present))
        default = -1 if op == "bfs" else np.inf
        value = [value.get(u, default) for u in labels]
    rank = op == "pr"
    np.testing.assert_allclose(
        value,
        expected,
        rtol=0,
        atol=6e-6 if rank and alpha == 0.85 else 5e-11 if rank else 0,
    )


def run(
    key,
    width,
    directed=True,
    compact=False,
    auto=False,
    partition="vertices",
    planned=False,
):
    count = {"w2": 2, "w3": 3}.get(key, 1)
    pairs = [case(directed, compact, i) for i in range(count)]
    graphs, refs = zip(*pairs)
    g = graphs[0]
    devices = tuple(reversed(range(width)))
    source = next(iter(g))
    extra = {"count": width} if auto else {"devices": devices}
    if planned:
        extra["retention"] = "planned"
    sequence = key
    if key == "w2":
        a, b, c = list(g)[:3]
        extra["updates"] = [[(a, b, 9.0), (a, b, 1.25)], [(a, c, 0.5)]]
    elif key == "custom":
        sequence = [
            ("pr", {"weight": "weight", "alpha": 0.72, "tol": 1e-14, "max_iter": 300}),
            ("sssp", {"weight": None}),
            "wcc",
        ]
        extra["cache_bytes"] = 0
    if compact:
        extra["output"] = "array"
    result = eg.gpu.run(
        graphs if count > 1 else g,
        sequence,
        backend="native",
        partition=partition,
        source=source,
        **extra,
    )
    n = len(_CYCLE[key]) * (1 if key == "custom" else 2)
    require(len(result.steps) == n, result)
    for i, step in enumerate(result.steps):
        require(step.backend == "native" and len(step.devices) == width, step)
        if not auto:
            require(step.devices == devices, step)
        check_step(key, i, step, pairs, compact)
    if key == "w2":
        if compact:
            for row, col in ((0, 1), (0, 2)):
                require(g._weight[g._position(row, col)] == refs[0][row, col], row)
                if not directed:
                    require(g._weight[g._position(col, row)] == refs[0][col, row], col)
        else:
            require(g[a][b]["weight"] == 1.25 and g[a][c]["weight"] == 0.5, "commits")
    exchange = {}
    for key_bytes in (
        "staged_payload_bytes",
        "peer_payload_bytes",
        "collective_delivery_bytes",
        "wcc_copy_saved_bytes",
    ):
        values = [getattr(step, key_bytes) for step in result.steps]
        if any(value is not None for value in values):
            exchange[key_bytes] = sum(value for value in values if value is not None)
            require(exchange[key_bytes] == result.cache[key_bytes], key_bytes)
        else:
            require(key_bytes not in result.cache, key_bytes)
    require(bool(exchange) == (width > 1), (exchange, width))
    for field in ("new_input_bytes", "reused_input_bytes"):
        amounts = [getattr(step, field) for step in result.steps]
        require(sum(amounts) == result.cache[field], field)
    require(result.cache["new_input_bytes"] > 0, "no input storage")
    if key == "w1":
        require(result.cache["reused_input_bytes"] > 0, "no repeated inputs")
    last = eg.gpu.last_execution()
    for field in (
        "backend",
        "operation",
        "solver",
        "devices",
        "new_input_bytes",
        "reused_input_bytes",
    ):
        require(last[field] == getattr(result.steps[-1], field), (field, last))
    cache = result.cache
    if planned:
        # W2 stops at both update barriers. W1 has no memory constraint.
        expected = {"w1": (0, 0), "w2": (5, 3), "w3": (23, 23), "custom": (2, 2)}
        require(cache["policy"] == "planned", cache)
        require(
            (cache["planned_queries"], cache["max_declared_lookahead"])
            == expected[key],
            cache,
        )
    require(sum(cache["device_bytes"].values()) == cache["bytes"], cache)
    if key in ("w2", "w3", "custom"):
        require(
            all(v <= cache["budgets"][d] for d, v in cache["device_bytes"].items()),
            cache,
        )
    if key == "custom":
        require(cache["bytes"] == 0, cache)
    if key == "w1":
        require(cache["hits"] > 0, cache)
    return {
        "name": key,
        "partition": partition,
        "directed": directed,
        "compact": compact,
        "selection": "count" if auto else "fixed",
        "width": width,
        "checks": n,
        "cache": cache,
        "exchange": exchange,
        "elapsed_ms": round(result.elapsed_ms, 4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", nargs="+", type=int, default=[1])
    parser.add_argument("--cases", nargs="+", default=["w1", "w2", "w3", "custom"])
    parser.add_argument("--partition", choices=("vertices", "work"), default="vertices")
    parser.add_argument(
        "--planned",
        action="store_true",
        help="Use declared next-use hints and check update boundaries.",
    )
    args = parser.parse_args()
    rows = []
    for width in args.counts:
        for key in args.cases:
            for directed, compact in [
                (True, False),
                (False, True),
                (True, True),
                (False, False),
            ]:
                rows.append(
                    run(
                        key,
                        width,
                        directed,
                        compact,
                        partition=args.partition,
                        planned=args.planned,
                    )
                )
        rows.append(
            run("w1", width, auto=True, partition=args.partition, planned=args.planned)
        )
    print(
        json.dumps(
            {"cases": rows, "checks": sum(r["checks"] for r in rows)}, sort_keys=True
        )
    )


if __name__ == "__main__":
    main()
