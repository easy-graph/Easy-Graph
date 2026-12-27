"""Check compiled compact workflows against SciPy in a fresh process.

Run on reserved logical CUDA ordinals. A successful run covers the public
dispatch path, the raw kernels and repeated reads on one shared layout.
"""

import argparse
import hashlib
import json
import sys
import time

from concurrent.futures import ThreadPoolExecutor

import cpp_easygraph as module
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as ref

import easygraph as eg


def reference(r, c, w, s):
    n = len(r) - 1
    a = sp.csr_matrix((np.ones(len(c)), c, r), shape=(n, n))
    weighted = sp.csr_matrix((w, c, r), shape=(n, n))
    bfs = ref.dijkstra(a, indices=s)
    bfs = np.where(np.isfinite(bfs), bfs, -1).astype(np.int32)
    distance = ref.dijkstra(weighted, indices=s)
    _, ids = ref.connected_components(a, directed=True, connection="weak")
    mins = np.full(n, n, dtype="i4")
    np.minimum.at(mins, ids, np.arange(n, dtype="i4"))
    matrix = sp.diags(1.0 / np.maximum(1, np.diff(r))) @ a
    empty = np.diff(r) == 0

    def walk(alpha, limit, tol):
        x = np.full(n, 1.0 / n)
        for step in range(1, limit + 1):
            y = alpha * (matrix.T @ x) + (1 - alpha + alpha * x[empty].sum()) / n
            err = np.abs(x - y).sum()
            x = y
            if err < tol:
                break
        return x, step

    return bfs, distance, mins[ids], walk


def generated(k):
    rng = np.random.default_rng(501 + 19 * k)
    nodes = [
        1,
        2,
        7,
        17,
        33,
        65,
        95,
        129,
        259,
        300,
        1023,
        1025,
        4097,
        65539,
        263,
        131073,
    ][k % 16]
    e = k // 16
    if k in (13, 29, 45):  # very long alternating directions
        n = 9001
        u = np.arange(n - 1)
        v = u + 1
        if k == 29:
            u, v = np.r_[u, v], np.r_[v, u]
        if k == 45:
            u, v = np.r_[u[::2], v[1::2]], np.r_[v[::2], u[1::2]]
        nodes = n
    else:
        u = rng.integers(0, nodes, (3 + e) * max(1, nodes - 2))
        v = rng.integers(0, nodes, len(u))
        if k % 6 == 0:
            v = v[:0]
            u = u[:0]
        if k % 6 == 1:
            v = v // 2
            u = u // 2
        if k % 6 == 3:
            v[: len(v) // 2] = 0
        if k % 6 == 5:
            u[: len(u) // 3] = 0
    a = sp.csr_matrix((np.ones(len(u)), (u, v)), shape=(nodes, nodes))
    a.sum_duplicates()
    a.sort_indices()
    w = rng.integers(0, [256, 3, 16][e], a.nnz, dtype="u1")
    return (
        a.indptr.astype("i4"),
        a.indices.astype("i4"),
        w,
        (nodes - 1 if k == 29 else 0),
    )


def verify(device, r, c, w, s, k):
    n = len(r) - 1
    bfs, paths, comp, walk = reference(r, c, w, s)
    t = time.perf_counter_ns()
    graph = module._CompactWorkflow(device, r, c, w, True)
    begin = time.perf_counter_ns()
    memory = graph._device_allocation[1]
    assert 0 < memory <= 8 * (len(r) + len(c)) + len(c) + 48 * n + 65536
    alpha = [0.85, 0.0, 0.95][k % 3]
    if k >= 45:
        alpha = 0.85
    limit = 1 if k % 8 == 0 else 400
    threshold = 1.0e-11
    rank, steps = walk(alpha, limit, threshold)
    gen = {"bfs": bfs, "wcc": comp, "sssp": paths, "pr": rank}

    def use(op):
        st = time.perf_counter_ns()
        v, i = graph.query(
            op, s, op == "sssp" and bool(len(c)), alpha, threshold, limit
        )
        dt = (time.perf_counter_ns() - st) * 1e-6
        assert v.dtype == gen[op].dtype and v.shape == gen[op].shape
        assert v.flags.c_contiguous and v.flags.aligned and v.flags.writeable
        # Large component labels use a private, zeroed column whose lifetime
        # is managed by the extension. Path columns can own a private mapping.
        if op == "wcc" and n >= (1 << 16):
            assert not v.flags.owndata and type(v.base).__name__ == "PyCapsule"
        elif op in ("bfs", "sssp") and v.nbytes >= 16 << 20 and not v.flags.owndata:
            assert type(v.base).__name__ == "PyCapsule"
        else:
            assert v.flags.owndata and v.base is None
        if op == "pr":
            assert 0 < i <= limit
            err = np.linalg.norm(v - rank, 1)
            assert err < 1e-10 and abs(v.sum() - 1.0) < 1.0e-10, (err, k, i, steps)
        else:
            err = 0
            np.testing.assert_array_equal(v, gen[op])
        return op, dt, err, hashlib.sha256(v).hexdigest(), i, v

    ops = ("bfs", "sssp", "wcc", "pr")
    result = [use(op) for op in ops]
    if k % 10 == 5:
        with ThreadPoolExecutor(4) as pool:
            repeat = list(pool.map(use, ops))
    else:
        repeat = [use(op) for op in ops]
    assert [x[3:5] for x in result] == [x[3:5] for x in repeat]
    # Hold both groups across reader destruction. Every returned column must
    # remain valid, including in the threaded repeat, and must be independent.
    del graph
    columns = result + repeat
    for position, (op, _, _, digest, _, v) in enumerate(columns):
        assert not any(np.shares_memory(v, x) for x in (r, c, w))
        assert not any(np.shares_memory(v, x[-1]) for x in columns[:position])
        assert hashlib.sha256(v).hexdigest() == digest, (op, k)
    first, second = result[2][-1], repeat[2][-1]
    first[0] = -1
    assert second[0] == comp[0] >= 0
    return {
        "device": device,
        "k": k,
        "n": n,
        "m": len(c),
        "memory": memory,
        "setup_ms": (begin - t) * 1e-6,
        "first_ms": [v[1] for v in result],
        "again_ms": [v[1] for v in repeat],
        "error": result[-1][2],
        "steps": result[-1][4],
        "checked_columns": len(columns),
        "component_owner": "numpy" if second.flags.owndata else "capsule",
        "sha": [v[3] for v in repeat],
    }


def check_w1(out, device, ref_values, expected_shared):
    assert [s.operation for s in out.steps] == ["pr", "wcc", "bfs", "sssp"] * 2
    assert out.cache["bytes"] > 0 and out.cache["misses"] == 1
    assert out.steps[0].new_input_bytes > 0
    assert out.cache["hits"] == 7 - expected_shared
    assert out.cache.get("shared_traversals", 0) == expected_shared
    for step in out.steps:
        assert step.backend == "cooperative" and step.devices == (device,)
        assert step.solver == "compiled_csr", step
        shared = expected_shared > 0 and step.operation == "sssp"
        assert step.shared_with == ("bfs" if shared else None), step
        target = ref_values[step.operation]
        assert step.value.dtype == target.dtype and step.value.shape == target.shape
        if step.operation == "pr":
            assert np.linalg.norm(step.value - target, 1) < 1.0e-10
            assert step.rank_float_steps == 0 and 1 <= step.rank_sweeps <= 200
        else:
            np.testing.assert_array_equal(step.value, target)


def public(device, sample):
    r, c, w, s = sample
    bfs, dist, component, walk = reference(r, c, w, s)
    rank, _ = walk(0.85, 200, 1e-6)
    ref_values = {"bfs": bfs, "sssp": dist[None, :], "wcc": component, "pr": rank}
    g = eg.gpu.from_csr(r, c, w)
    # With unit costs (including no edges), each SSSP can use the preceding BFS.
    expected_shared = 2 if np.all(np.asarray(w) == 1) else 0
    out = g.run("w1", source=s, devices=[device])
    check_w1(out, device, ref_values, expected_shared)
    steps = len(out.steps)
    if not len(c):
        separate = g.run("w1", source=s, devices=[device], fuse=False)
        check_w1(separate, device, ref_values, 0)
        steps += len(separate.steps)
    second = g.run(["dijkstra", ("sssp", {"weight": None})], source=s, devices=[device])
    assert all(step.solver == "compiled_csr" for step in second.steps)
    np.testing.assert_array_equal(second.last("dijkstra"), dist)
    np.testing.assert_array_equal(
        second.last("sssp")[0], np.where(bfs < 0, np.inf, bfs)
    )
    return {"hits": out.cache["hits"], "steps": steps + len(second.steps)}


def ordinary(device):
    """Check the normal EasyGraph API, including edits and non-integer labels."""
    labels = ["A", ("middle", 2), 9, "isolated"]
    scores = []
    for cls in (eg.Graph, eg.DiGraph):
        g = cls()
        g.add_nodes_from(labels)
        g.add_edge(labels[0], labels[1], weight=0)
        g.add_edge(labels[1], labels[2], weight=255)
        for version in range(3):
            if version == 1:
                g[labels[0]][labels[1]]["weight"] = 4
            if version == 2:
                g.add_edge(labels[0], labels[-1], weight=1)
            run = eg.gpu.run(g, "w1", source="A", cycles=1, devices=[device])
            assert all(
                step.solver == "compiled_csr" and step.devices == (device,)
                for step in run.steps
            )
            rank = run.last("pr")
            directed = g.is_directed()
            rows = [list(g.adj[u]) for u in labels]
            sinks = sum(rank[k] for k, edges in zip(labels, rows) if not edges)
            target = {k: (0.15 + 0.85 * sinks) / len(labels) for k in labels}
            for u, edges in zip(labels, rows):
                for v in edges:
                    target[v] += 0.85 * rank[u] / len(edges)
            residual = sum(abs(rank[k] - target[k]) for k in labels)
            assert residual < 1e-6 and abs(sum(rank.values()) - 1) < 1e-12
            expected = [set(labels)] if version == 2 else [set(labels[:3]), {labels[3]}]
            assert run.last("wcc") == expected
            bfs = dict(zip(labels, [0, 1, 2]))
            sssp = dict(zip(labels, [0, 4 if version else 0, 259 if version else 255]))
            if version == 2:
                bfs[labels[3]] = sssp[labels[3]] = 1
            assert run.last("bfs") == bfs and run.last("sssp") == {"A": sssp}
            assert all(type(x) is int for x in run.last("bfs").values())
            scores.append(
                {"directed": directed, "generation": version, "residual": residual}
            )
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", type=int, default=[0])
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if "cupy" in sys.modules:
        raise RuntimeError(
            "Start in a fresh Python process without CuPy already loaded"
        )
    if len(set(args.devices)) != len(args.devices):
        raise ValueError("Expected unique device IDs")
    for device in args.devices:
        if not module._compact_cooperative(device):
            raise RuntimeError(
                "A matching cooperative CUDA build and device are required"
            )
        for k in range(48):
            sample = generated(k)
            record = verify(device, *sample, k)
            if k == 0:
                record["ordinary"] = ordinary(device)
            if k in (0, 3, 5, 11, 15, 19, 22, 27, 29, 37, 45, 47):
                record["public"] = public(device, sample)
            print(json.dumps(record, allow_nan=False), flush=True)
            assert "cupy" not in sys.modules


if __name__ == "__main__":
    main()
