"""Exercise vector starts on weighted and unweighted graphs with sinks."""
import json

import cpp_easygraph as cpp
import numpy as np

import easygraph as eg


def check(devices, weighted, mode, partition):
    rng = np.random.default_rng(55031)
    n = 1031
    src = rng.zipf(1.5, 11002) % n
    edges = np.zeros((n, n))
    edges[src, rng.integers(n, size=len(src))] = (
        rng.uniform(0.5, 3.0, len(src)) if weighted else 1.0
    )
    edges[10:14, :] = 0.0
    r, c = np.nonzero(edges)
    indptr = np.cumsum(np.r_[0, np.bincount(r, minlength=n)], dtype=np.int32)
    g = eg.gpu.from_csr(
        indptr, c.astype(np.int32), edges[r, c] if weighted else None, directed=True
    )
    snap = g.prepare(graph_id="version", devices=devices, partition=partition)
    method = "weighted_pr" if weighted else "pr"
    with eg.gpu.Session.native(
        {"g": snap}, devices=devices, output_mode=mode
    ) as session:
        first = session.query("g", method, {"tolerance_l1": 1.0e-12})
        seed = first.values.copy()
        todo = session.request("g", method, {"tolerance_l1": 1.0e-11, "nstart": seed})
        seed.fill(0.0)
        again = session.execute(todo)
        assert again.backend_metrics["initial_rank_h2d_bytes"] == n * 8
        assert again.backend_metrics["iterations"] == 1
        assert first.backend_metrics["iterations"] > 1
        assert first.backend_metrics["initial_rank_h2d_bytes"] == 0
        assert not np.shares_memory(first.values, again.values)
        np.testing.assert_allclose(first.values, again.values, rtol=0, atol=1e-11)
        total = edges.sum(axis=1)
        a = edges / np.maximum(total, 1.0e-200)[:, None]
        a[total == 0] = 1.0 / n
        x = np.full(n, 1.0 / n)
        for _ in range(1024):
            y = 0.85 * (a.T @ x) + 0.15 / n
            if np.abs(y - x).sum() < 1.0e-14:
                break
            x = y
        else:
            raise AssertionError("reference convergence")
        np.testing.assert_allclose(first.values, y, atol=1e-11, rtol=0)
        rev = rng.random(n)
        alt = session.query("g", method, {"nstart": rev, "tolerance_l1": 1.0e-12})
        np.testing.assert_allclose(alt.values, y, atol=1e-11, rtol=0)
        assert alt.values.flags.owndata and not alt.values.flags.writeable
        for invalid in (np.nan, -1.0, np.inf, 0.0):
            try:
                session.request("g", method, {"nstart": np.full(n, invalid)})
            except ValueError:
                pass
            else:
                raise AssertionError("rejected invalid seeds")
        for wrong in (
            b"x",
            np.full(n, np.nan).tobytes(),
            np.zeros(n).tobytes(),
            np.full(n, -1.0).tobytes(),
        ):
            try:
                cpp.cpp_egmgpu_partitioned_pagerank(
                    snap._native, 0.85, 1000, 1.0e-10 / n, devices, initial_f64=wrong
                )
            except ValueError:
                pass
            else:
                raise AssertionError("raw seed must be checked")
        answer = session.query("g", method, {"nstart": rev, "tolerance_l1": 1e-12})
        np.testing.assert_allclose(answer.values, y, atol=1e-11, rtol=0)
        return dict(
            method=method,
            mode=mode,
            n=n,
            devices=devices,
            partition=partition,
            cold=first.backend_metrics["iterations"],
            warm=again.backend_metrics["iterations"],
            alternate=alt.backend_metrics["iterations"],
            error=float(np.abs(alt.values - y).max()),
        )


def update_run(devices, directed, compact, start, backend, partition):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.csgraph import shortest_path

    n = 193
    rng = np.random.default_rng(42411)
    adj = np.zeros((n, n))
    u, v = rng.integers(0, n - 4, size=(2, 980))
    adj[u, v] = rng.integers(1, 18, size=len(v))
    adj[0, 1], adj[1, 2], adj[0, 2], adj[3, 0] = 2, 3, 9, 6
    np.fill_diagonal(adj, 0.0)
    if not directed:
        adj = np.maximum(adj, adj.T)
    src, dst = np.nonzero(adj)
    labels = range(n) if compact else tuple("v" + str(x) for x in range(n))
    if compact:
        offsets = np.cumsum(np.r_[0, np.bincount(src, minlength=n)], dtype=np.int32)
        g = eg.gpu.from_csr(
            offsets,
            dst.astype(np.int32),
            adj[src, dst].astype(np.uint8),
            directed=directed,
        )
    else:
        g = eg.DiGraph() if directed else eg.Graph()
        g.add_nodes_from(labels)
        for a, b in zip(src, dst):
            g.add_edge(labels[a], labels[b], weight=float(adj[a, b]))
    batches = [
        [(0, 2, 3.0), (0, 2, 1.0)],
        [],
        [(0, 2, 13.0), (1, 2, 2.5)],
        [(3, 0, 4.0)],
    ]
    updates = [
        [(labels[a], labels[b], cost) for a, b, cost in batch] for batch in batches
    ]
    with eg.gpu.use(devices=devices):
        run = eg.gpu.run(
            g,
            "q3",
            source=labels[0],
            updates=updates,
            backend=backend,
            rank_start=start,
            partition=partition,
            output="array",
        )
    assert len(run.steps) == 4 * len(batches)
    worst = 0.0
    expected = (len(batches) - 1) * 8 * n if start == "previous" else 0
    for index, batch in enumerate(batches):
        for a, b, cost in batch:
            adj[a, b] = cost
            if not directed:
                adj[b, a] = cost
        steps = run.steps[index * 4 : index * 4 + 4]
        bfs, sssp, wcc, pr = steps
        assert [step.operation for step in steps] == ["bfs", "sssp", "wcc", "pr"]
        for step in steps:
            want = "native" if backend == "native" else "cooperative"
            assert (step.cycle, step.graph_index) == (index, 0)
            assert step.backend == want and tuple(step.devices) == devices, (want, step)
        assert (pr.initial_rank_h2d_bytes or 0) == (8 * n if index and expected else 0)
        a = csr_matrix(adj)
        dist = shortest_path(a, directed=directed, indices=0, unweighted=True)
        np.testing.assert_array_equal(bfs.value, np.where(np.isfinite(dist), dist, -1))
        np.testing.assert_array_equal(
            sssp.value, shortest_path(a, directed=directed, indices=[0])
        )
        _, parts = connected_components(a, directed=directed, connection="weak")
        least = np.full(n, n)
        np.minimum.at(least, parts, np.arange(n))
        np.testing.assert_array_equal(wcc.value, least[parts])
        p = adj.copy()
        p[p.sum(1) == 0] = 1.0
        p /= p.sum(1)[:, None]
        x = pr.value
        delta = np.linalg.norm(0.85 * p.T @ x + 0.15 / n - x, ord=1)
        assert np.all(x >= 0) and abs(x.sum() - 1) < 1.0e-8 and delta <= 1.0e-6, (
            delta,
            x.sum(),
        )
        optimum = np.linalg.solve(np.eye(n) - 0.85 * p.T, np.full(n, 0.15 / n))
        assert np.linalg.norm(optimum - x, ord=1) <= delta / 0.15 + 2.0e-12
        worst = max(worst, float(delta))
    totals = {}
    for key in (
        "initial_rank_h2d_bytes",
        "initial_rank_resident_bytes",
        "rank_sum_weight_full_h2d_bytes",
        "rank_sum_patch_h2d_bytes",
        "rank_sum_cow_d2d_bytes",
    ):
        values = [getattr(step, key) or 0 for step in run.steps]
        totals[key] = sum(values)
        assert totals[key] == run.cache.get(key, 0), key
        if key == "initial_rank_resident_bytes":
            assert not any(values[:4])
            assert all(v in (0, 8 * n) for v in values)
            assert start == "resident" or not any(values)
    assert totals["initial_rank_h2d_bytes"] == expected
    return dict(
        op="q3",
        devices=devices,
        directed=directed,
        compact=compact,
        rank_start=start,
        backend=backend,
        partition=partition,
        steps=len(run.steps),
        residual=worst,
        **totals,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=int, nargs="+", required=True)
    args = parser.parse_args()
    ids = tuple(args.devices)
    if not ids or len(set(ids)) != len(ids) or min(ids) < 0:
        parser.error("Use distinct logical GPU ordinals")
    if not __debug__:
        raise RuntimeError("This verification script requires assertions enabled")
    for weighted in (True, False):
        for mode, partition in (("owned", "vertices"), ("legacy", "work")):
            print(json.dumps(check(ids, weighted, mode, partition)), flush=True)
    for directed in (True, False):
        for compact in (True, False):
            for start, backend, partition in (
                ("uniform", "native", "vertices"),
                ("previous", "native", "work"),
                ("resident", "native", "work"),
                ("resident", "native", "vertices"),
                ("uniform", "auto", "vertices"),
            ):
                print(
                    json.dumps(
                        update_run(ids, directed, compact, start, backend, partition)
                    ),
                    flush=True,
                )
