"""Check each public result, track actual CUDA kernel devices, and time hot calls.

Run once per placement in a fresh process. Times include eager consumption
of the result on the host. Auto selects devices once per operator, then
pins them for warmup, timing and the separate cooperative replay.
Legacy calls have no device receipt, so only timings collected under
--profile have a verified GPU count and these include profiler overhead.
"""
import argparse
import collections.abc
import json
import math
import os
import statistics
import sys
import time

from contextlib import contextmanager
from contextlib import nullcontext
from pathlib import Path

import networkx as nx
import numpy as np

import easygraph as eg


def fixture(n, seed, kind="random"):
    if kind == "circulant":
        undirected = nx.circulant_graph(n, [1, 2, 3, 33, 257])
        undirected.remove_edges_from(list(nx.selfloop_edges(undirected)))
    else:
        undirected = nx.gnm_random_graph(n, 3 * n, seed=seed)
        undirected.add_edges_from((i, (i + 1) % n) for i in range(n - 1))
    u, d = nx.Graph(), nx.DiGraph()
    eu, ed = eg.Graph(), eg.DiGraph()
    for g in (u, d, eu, ed):
        g.add_nodes_from(range(n))
    for a, b in sorted(undirected.edges()):
        weight = 1 + (13 * a + 7 * b) % 11
        for g in (u, d, eu, ed):
            g.add_edge(a, b, weight=weight)
        if a % 3 == 0:
            for g in (d, ed):
                g.add_edge(b, a, weight=weight)
    return u, d, eu, ed


def scores(values, graph):
    if isinstance(values, collections.abc.Mapping):
        return dict(values)
    return {graph.index2node[i]: float(value) for i, value in enumerate(values)}


def groups(components):
    return sorted(sorted(component) for component in components)


def forest(tree, graph):
    checked = nx.Graph()
    checked.add_nodes_from(tree.nodes)
    edges = tree.edges(data=True) if isinstance(tree, nx.Graph) else tree.edges
    for u, v, data in edges:
        weight = data.get("weight", 1)
        if not graph.has_edge(u, v) or graph[u][v].get("weight", 1) != weight:
            raise AssertionError(
                "forest edge is absent from the input or has a different weight"
            )
        checked.add_edge(u, v, weight=weight)
    return (
        sorted(checked),
        groups(nx.connected_components(checked)),
        checked.number_of_edges(),
        checked.size(weight="weight"),
        nx.is_forest(checked),
    )


def hierarchy(graph):
    result = {}
    for node in graph:
        neighbors = list(graph[node])
        if len(neighbors) <= 1:
            result[node] = 0.0
        else:
            c = np.array([nx.local_constraint(graph, node, t) for t in neighbors])
            p = c / c.sum()
            result[node] = sum(p * np.log(len(p) * p)) / np.log(len(p))
    return result


def cases(u, d, eu, ed):
    n = len(u)
    sources = list(range(min(n, 4)))
    yield "PageRank", lambda: dict(
        eg.pagerank(ed, alpha=0.85, weight=None, tol=1e-10, max_iter=1000)
    ), lambda: nx.pagerank(d, weight=None, tol=1e-13, max_iter=1000)
    yield "Betweenness", lambda: scores(
        eg.betweenness_centrality(eu), eu
    ), lambda: nx.betweenness_centrality(u)
    yield "Closeness", lambda: scores(
        eg.closeness_centrality(eu), eu
    ), lambda: nx.closeness_centrality(u)
    yield "LCC", lambda: dict(eg.clustering(eu)), lambda: nx.clustering(u)
    yield "WCC", lambda: groups(eg.connected_components(eu)), lambda: groups(
        nx.connected_components(u)
    )
    yield "SCC", lambda: groups(eg.strongly_connected_components(ed)), lambda: groups(
        nx.strongly_connected_components(d)
    )
    yield "K-Core", lambda: scores(eg.k_core(eu), eu), lambda: nx.core_number(u)
    yield "BFS", lambda: dict(eg.bfs(eu, 0)), lambda: dict(
        nx.single_source_shortest_path_length(u, 0)
    )
    yield "Dijkstra", lambda: dict(
        eg.single_source_dijkstra(eu, 0)
    ), lambda: nx.single_source_dijkstra_path_length(u, 0)
    yield "Bellman-Ford", lambda: {
        s: dict(v) for s, v in eg.multi_source_bellman_ford(eu, sources).items()
    }, lambda: {s: nx.single_source_bellman_ford_path_length(u, s) for s in sources}
    yield "SSSP", lambda: {
        s: dict(v) for s, v in eg.multi_source_dijkstra(eu, sources).items()
    }, lambda: {s: nx.single_source_dijkstra_path_length(u, s) for s in sources}
    yield "MST", lambda: forest(eg.minimum_spanning_tree(eu), u), lambda: forest(
        nx.minimum_spanning_tree(u), u
    )
    yield "Effective size", lambda: dict(
        eg.effective_size(eu)
    ), lambda: nx.effective_size(u)
    yield "Efficiency", lambda: dict(eg.efficiency(eu)), lambda: {
        v: val / u.degree(v) if u[v] else math.nan
        for v, val in nx.effective_size(u).items()
    }
    yield "Constraint", lambda: dict(eg.constraint(eu)), lambda: nx.constraint(u)
    yield "Hierarchy", lambda: dict(eg.hierarchy(eu)), lambda: hierarchy(u)


def public_cases(n, seed, kind="random"):
    u, d, eu, ed = fixture(n, seed, kind)
    overrides = {}
    if kind == "circulant" and n > 2:
        # All vertices are equivalent under rotation. The sum of unnormalized
        # betweennesses is the sum over unordered pairs of (distance - 1),
        # even when multiple shortest paths tie.
        distance_sum = sum(nx.single_source_shortest_path_length(u, 0).values())
        bc = (distance_sum - (n - 1)) / ((n - 1) * (n - 2))
        close = (n - 1) / distance_sum
        overrides["Betweenness"] = lambda: dict.fromkeys(u, bc)
        overrides["Closeness"] = lambda: dict.fromkeys(u, close)
        size = nx.effective_size(u, nodes=[0])[0]
        constraint = nx.constraint(u, nodes=[0])[0]
        local = np.array([nx.local_constraint(u, 0, v) for v in u[0]])
        fractions = local / local.sum()
        h = np.sum(fractions * np.log(len(local) * fractions)) / np.log(len(local))
        overrides["Effective size"] = lambda: dict.fromkeys(u, size)
        overrides["Efficiency"] = lambda: dict.fromkeys(u, size / u.degree(0))
        overrides["Constraint"] = lambda: dict.fromkeys(u, constraint)
        overrides["Hierarchy"] = lambda: dict.fromkeys(u, h)

    def spanning_tree():
        # Accessing the graph can finish a deferred forest conversion.
        tree = eg.minimum_spanning_tree(eu)
        tuple(tree.nodes)
        tuple(tree.edges)
        return tree

    # Materialize components and trees in the measured call. Validation
    # of edges, score vectors and component labels runs outside the clock.
    direct = {
        "Betweenness": (lambda: eg.betweenness_centrality(eu), lambda x: scores(x, eu)),
        "Closeness": (lambda: eg.closeness_centrality(eu), lambda x: scores(x, eu)),
        "K-Core": (lambda: eg.k_core(eu), lambda x: scores(x, eu)),
        "MST": (spanning_tree, lambda x: forest(x, u)),
        "WCC": (lambda: list(eg.connected_components(eu)), groups),
        "SCC": (lambda: list(eg.strongly_connected_components(ed)), groups),
    }
    for name, fn, oracle in cases(u, d, eu, ed):
        fn, normalize = direct.get(name, (fn, lambda x: x))
        yield name, fn, overrides.get(name, oracle), normalize


def assert_equal(a, b):
    if isinstance(b, dict):
        if not isinstance(a, collections.abc.Mapping) or a.keys() != b.keys():
            raise AssertionError("Different result keys")
        for k in b:
            assert_equal(a[k], b[k])
    elif isinstance(b, (tuple, list)):
        if not isinstance(a, (tuple, list)) or len(a) != len(b):
            raise AssertionError("Different result lengths")
        for left, right in zip(a, b):
            assert_equal(left, right)
    elif isinstance(b, (int, bool, np.integer)):
        if not np.isscalar(a) or a != b:
            raise AssertionError((a, b))
    elif not np.isscalar(a) or not (
        math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-8)
        or (math.isnan(a) and math.isnan(b))
    ):
        raise AssertionError((a, b))


def execution(name, fixed, previous=None):
    """Reject fallback, stale results and changed explicit placements."""
    decision = eg.gpu.last_execution() or {}
    op = {
        "PageRank": "pr",
        "Betweenness": "bc",
        "K-Core": "kcore",
        "Bellman-Ford": "bellman_ford",
        "Effective size": "effective_size",
    }.get(name, name.lower())
    devices = tuple(decision.get("devices", ()))
    if (
        decision.get("backend") != "cooperative"
        or decision.get("operation") != op
        or not devices
        or len(set(devices)) != len(devices)
        or any(type(d) is not int or d < 0 for d in devices)
        or (fixed is not None and devices != fixed)
    ):
        raise RuntimeError(f"Unexpected execution for {name}: {decision}")
    if previous is not None and decision.get("solver") != previous.get("solver"):
        raise RuntimeError(
            f"Changed solver for {name}: {previous.get('solver')} ->"
            f" {decision.get('solver')}"
        )
    return decision


def kernel_counts(records, devices, name):
    counts = {}
    for device, first, last in records:
        if not 0 < first < last:
            raise RuntimeError(f"Incomplete kernel record for {name}")
        counts[device] = counts.get(device, 0) + 1
    if not counts or set(counts) != set(devices):
        raise RuntimeError(f"Expected kernels on {devices} for {name}, got {counts}")
    return counts


def _timed(fn):
    start = time.perf_counter_ns()
    result = fn()
    return result, (time.perf_counter_ns() - start) / 1e6


@contextmanager
def _profiler():
    """Register CUPTI once, enabling activity only inside each capture."""
    import ctypes

    from cupti import cupti

    kind = cupti.ActivityKind.CONCURRENT_KERNEL
    records = []

    def completed(batch):
        records.extend((r.device_id, r.start, r.end) for r in batch if r.kind == kind)

    def synchronize(devices):
        # Native calls return synchronous host results. Importing CuPy here
        # would disable the compiled dispatcher for the replay.
        cp = sys.modules.get("cupy")
        if cp is None:
            return
        for device in devices:
            with cp.cuda.Device(device):
                cp.cuda.runtime.deviceSynchronize()

    def capture(fn, row, normalize, expected, count):
        decision = row["decision"]
        devices = tuple(decision["devices"]) if decision else tuple(range(count))
        synchronize(devices)
        records.clear()
        cupti.activity_enable(kind)
        try:
            cupti.activity_flush_all(1)
            if records:
                raise RuntimeError("Unexpected kernel before the profiled call")
            result, elapsed = _timed(fn)
            synchronize(devices)
            cupti.activity_flush_all(1)
            dropped = ctypes.c_size_t()
            cupti.activity_get_num_dropped_records(0, 0, ctypes.addressof(dropped))
            if dropped.value:
                raise RuntimeError(f"CUPTI dropped {dropped.value} activity records")
            if decision:
                execution(row["function"], devices, decision)
            counts = kernel_counts(records, devices, row["function"])
        finally:
            cupti.activity_disable(kind)
        assert_equal(normalize(result), expected)
        return elapsed, counts

    cupti.activity_register_callbacks(lambda: (8 * 1024 * 1024, 0), completed)
    try:
        yield capture
    finally:
        cupti.finalize()


def profile_devices(calls, count):
    """Measure real, completed kernels directly through NVIDIA CUPTI."""
    with _profiler() as capture:
        for fn, row, normalize, expected in calls:
            _, counts = capture(fn, row, normalize, expected, count)
            row.update(kernel_counts=counts, correct=True)


def _measure(a, row, fn, normalize, expected, fixed, capture):
    name = row["function"]
    if a.backend == "auto":
        # Keep the first automatic call separate. A new pinned scope needs
        # its own warmup, and cannot switch width during the hot samples.
        with eg.gpu.use(count=a.count):
            result, row["selection_ms"] = _timed(fn)
            row["selection"] = execution(name, None)
            fixed = tuple(row["selection"]["devices"])
            if a.count is not None and len(fixed) != a.count:
                raise RuntimeError(f"Requested {a.count} GPUs for {name}, got {fixed}")
            assert_equal(normalize(result), expected)

    with eg.gpu.use(devices=fixed) if a.backend == "auto" else nullcontext():
        for _ in range(a.repeats + 1):
            if capture and a.backend == "legacy":
                elapsed, counts = capture(fn, row, normalize, expected, a.count)
                row.setdefault("sample_kernel_counts", []).append(counts)
            else:
                result, elapsed = _timed(fn)
                if fixed is not None:
                    row["decision"] = execution(name, fixed, row["decision"])
                assert_equal(normalize(result), expected)
            row["wall_ms"].append(elapsed)
        if capture:
            if a.backend == "legacy":
                row["kernel_counts"] = {
                    0: sum(c[0] for c in row["sample_kernel_counts"])
                }
            else:
                # Replay before any later operator can load a different backend.
                _, row["kernel_counts"] = capture(fn, row, normalize, expected, a.count)
    row["median_ms"] = statistics.median(row["wall_ms"][1:])
    row["p95_ms"] = float(np.percentile(row["wall_ms"][1:], 95))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--count", type=int, help="GPU count (default 1, automatic for --backend auto)"
    )
    p.add_argument("--nodes", type=int, default=128)
    p.add_argument("--graph", choices=("random", "circulant"), default="random")
    p.add_argument("--seed", type=int, default=12082026)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--only", nargs="+")
    p.add_argument(
        "--backend",
        choices=("cooperative", "auto", "legacy", "cpu"),
        default="cooperative",
    )
    p.add_argument(
        "--profile",
        action="store_true",
        help="collect device kernel counts (requires cupti-python matching CUDA)",
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.count is None and a.backend != "auto":
        a.count = 0 if a.backend == "cpu" else 1
    if min(a.nodes, a.repeats) < 1 or (
        a.count is not None and a.count < (0 if a.backend == "cpu" else 1)
    ):
        p.error(
            "Expected positive node and repeat counts and at least one device for GPU"
            " runs"
        )
    if a.backend == "cpu" and a.profile:
        p.error("--profile requires GPU execution")
    fixed = tuple(range(a.count)) if a.backend == "cooperative" else None
    if a.backend == "cooperative":
        eg.gpu.enable(devices=fixed)
    elif a.backend == "cpu":
        os.environ["EASYGRAPH_ENABLE_GPU"] = "FALSE"
    elif a.backend == "legacy":
        if a.count != 1:
            p.error("legacy supports only --count 1")
        from easygraph._gpu_context import require_cuda_visibility

        require_cuda_visibility()
        import cpp_easygraph as cpp

        if not hasattr(cpp, "cpp_egmgpu_probe_topology"):
            raise RuntimeError("Legacy execution requires a CUDA-enabled extension")
        topology = cpp.cpp_egmgpu_probe_topology()
        if not topology["runtime_available"] or 0 not in {
            d["device_id"] for d in topology["devices"]
        }:
            raise RuntimeError("Requested legacy CUDA devices unavailable")
        os.environ["EASYGRAPH_ENABLE_GPU"] = "TRUE"
        os.environ["EASYGRAPH_GPU_STRICT_ERRORS"] = "TRUE"
        os.environ["EASYGRAPH_GPU_ADAPTIVE_HOST"] = "FALSE"
    data = {
        "backend": a.backend,
        "count": a.count,
        "nodes": a.nodes,
        "seed": a.seed,
        "graph": a.graph,
        "kernel_activity_verified": False,
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "rows": [],
    }
    if a.backend == "legacy":
        data.update(count=None, requested_count=a.count, timing_profiled=a.profile)
    with _profiler() if a.profile else nullcontext() as capture:
        for name, fn, oracle, normalize in public_cases(a.nodes, a.seed, a.graph):
            if a.only and name not in a.only:
                continue
            row = {"function": name, "wall_ms": [], "decision": None}
            try:
                _measure(a, row, fn, normalize, oracle(), fixed, capture)
                row["correct"] = True
            except Exception as e:
                import traceback

                row.update(
                    correct=False, error=repr(e), traceback=traceback.format_exc()
                )
            if a.backend == "legacy":
                row["gpu_verified"] = bool(row.get("kernel_counts"))
            data["rows"].append(row)
            a.output.write_text(json.dumps(data, indent=2))
            print(
                name,
                row.get("median_ms"),
                row.get("kernel_counts"),
                row.get("error"),
                flush=True,
            )
    if a.only and set(a.only).difference(r["function"] for r in data["rows"]):
        p.error("Unknown function in --only")
    if a.profile and data["rows"]:
        data["kernel_activity_verified"] = all(
            r.get("kernel_counts") for r in data["rows"]
        )
        if a.backend == "legacy" and data["kernel_activity_verified"]:
            data["count"] = a.count
        a.output.write_text(json.dumps(data, indent=2))
        print(
            "CUDA kernel counts",
            {r["function"]: r.get("kernel_counts") for r in data["rows"]},
            flush=True,
        )
    if not all(r["correct"] for r in data["rows"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
