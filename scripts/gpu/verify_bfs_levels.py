"""Independent BFS distances, exact frontier history and sparse/dense handoff."""

import argparse
import json
import os

from collections import deque
from contextlib import contextmanager

import numpy as np

import easygraph as eg


def build(case):
    n = 4095 if case == "small" else 5003
    adj = [set() for _ in range(n)]
    if case in ("chain", "small", "isolates"):
        for v in range(n - 1):
            if case != "isolates" or v % 101:
                adj[v].add(v + 1)
                adj[v + 1].add(v)
    elif case in ("hub", "handoff", "dense"):
        degree = {"hub": n - 2, "handoff": 400, "dense": 1200}[case]
        # Initial sparse layer, then a wide layer, duplicate targets and a
        # long sparse tail. Includes rows sharing a warp and partial words.
        adj[0].add(1)
        adj[1].update(range(2, degree + 2))
        for v in range(2, n - 1):
            adj[v].update((v + 1, 2))
    elif case == "cyclic":
        rng = np.random.default_rng(79003)
        for v in range(n):
            adj[v].update(int(x) for x in rng.integers(n, size=v % 7))
    else:
        raise ValueError(case)
    ptr = np.r_[0, np.cumsum([len(a) for a in adj])]
    col = [u for a in adj for u in sorted(a)]
    return eg.gpu.from_csr(ptr, col), adj


def expected(adj, src):
    distances = np.full(len(adj), np.inf)
    distances[src] = 0
    queue = deque([src])
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if np.isinf(distances[v]):
                distances[v] = distances[u] + 1
                queue.append(v)
    levels = np.bincount(distances[np.isfinite(distances)].astype(np.int64))
    return distances, levels.tolist()


@contextmanager
def levels_enabled(enabled, name="EGGPU_BFS_LOCAL_LEVELS"):
    previous = os.environ.get(name)
    os.environ[name] = str(int(enabled))
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


def check(devices, case):
    graph, adj = build(case)
    prepared = eg.gpu.prepare(graph, devices=devices, projection="topology")
    rows = []
    with eg.gpu.Session.native({"G": prepared}, devices=devices) as session:
        for source in (0, len(adj) - 1):
            values, levels = expected(adj, source)
            previous = None
            for enabled in (False, True, True):
                with levels_enabled(enabled):
                    result = session.query("G", "bfs", {"source": source})
                np.testing.assert_array_equal(result.values, values)
                data = result.backend_metrics
                trace = data["frontier_trace"]
                if [d["active_vertices"] for d in trace] != levels:
                    raise AssertionError("Unexpected BFS frontier sizes")
                if previous is not None and previous != trace:
                    raise AssertionError("Frontier history changed across local modes")
                previous = trace
                if data["reachable_vertex_count"] != sum(levels) or data[
                    "iterations"
                ] != len(levels):
                    raise AssertionError(
                        "Incorrect BFS reachability or iteration count"
                    )
                batches = data["bfs_local_sparse_batches"]
                local = data["bfs_local_sparse_levels"]
                if not 0 <= batches <= local <= len(levels) or bool(batches) != bool(
                    local
                ):
                    raise AssertionError(("Invalid local BFS counters", batches, local))
                if len(devices) > 1 or case == "small" or not enabled:
                    if batches or local:
                        raise AssertionError("Unexpected local BFS batch")
                if local:
                    if any(t["frontier_kind"] != "sparse" for t in trace[:local]):
                        raise AssertionError("Expected sparse local levels")
                    if case == "chain" and (batches < 3 or local != len(levels)):
                        raise AssertionError("Chain did not use all local levels")
                    if case == "dense" and source == 0:
                        if local == len(levels) or not any(
                            t["frontier_kind"] == "dense" for t in trace
                        ):
                            raise AssertionError("Missing sparse-to-dense handoff")
                rows.append(
                    {
                        "devices": devices,
                        "graph": case,
                        "source": source,
                        "enabled": enabled,
                        "levels": len(levels),
                        "batches": batches,
                        "fused_levels": local,
                    }
                )
    return rows


def check_gather(devices, levels):
    # The last rows are isolated. Finite labels are exactly 0..levels-1.
    n = 65541
    ptr = np.minimum(np.arange(n + 1), levels - 1)
    graph = eg.gpu.from_csr(ptr, np.arange(1, levels))
    prepared = eg.gpu.prepare(graph, devices=devices, projection="topology")
    expected = np.full(n, np.inf)
    expected[:levels] = np.arange(levels)
    width = 1 if levels < 255 else 2 if levels < 65535 else 4
    records = []
    with eg.gpu.Session.native({"G": prepared}, devices=devices) as session:
        for pack in (True, False, True):
            with levels_enabled(pack, "EGGPU_BFS_PACK_OUTPUT"):
                result = session.query("G", "bfs", {"source": 0})
            np.testing.assert_array_equal(result.values, expected)
            data = result.backend_metrics
            size = width if pack else 8
            if (
                data["bfs_gather_element_bytes"] != size
                or data["output_gather_bytes"] != n * size
            ):
                raise AssertionError("Incorrect BFS gather width or payload")
            if data["reachable_vertex_count"] != levels or data["iterations"] != levels:
                raise AssertionError(
                    "Incorrect BFS gather reachability or iteration count"
                )
            records.append(
                {
                    "levels": levels,
                    "devices": devices,
                    "packed": pack,
                    "gather_bytes": data["output_gather_bytes"],
                }
            )
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts", nargs="+", type=int, default=[1])
    parser.add_argument("--require-local", action="store_true")
    args = parser.parse_args()
    if min(args.counts) < 1:
        parser.error("GPU counts must be positive")
    rows = []
    for count in args.counts:
        for case in ("small", "chain", "isolates", "handoff", "dense", "hub", "cyclic"):
            if count > 1 and case in ("small", "chain", "handoff"):
                continue
            rows.extend(check(tuple(reversed(range(count))), case))
    if args.require_local:
        required = [
            r
            for r in rows
            if r["enabled"] and len(r["devices"]) == 1 and r["graph"] != "small"
        ]
        if not required or not all(r["batches"] > 0 for r in required):
            raise AssertionError("Expected local BFS batches on one GPU")
    for count in args.counts:
        for levels in (2, 254, 255, 65534, 65535) if count == 1 else (2, 255):
            rows.extend(check_gather(tuple(range(count)), levels))
    print(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    main()
