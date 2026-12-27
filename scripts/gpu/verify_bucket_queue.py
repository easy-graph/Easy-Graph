"""Cross-check native SSSP bucket promotion against Dijkstra and the scan path.

The graph is synthetic. No dataset, driver configuration or device reservation
is changed. Run on an allocated device group with a freshly installed build.
"""

import argparse
import heapq
import json
import os
import tempfile

from contextlib import contextmanager
from pathlib import Path

import numpy as np

import easygraph as eg

from easygraph.gpu.io import write_partitioned_csr


def dijkstra(rows, source):
    d = np.full(len(rows), np.inf)
    d[source] = 0
    todo = [(0.0, source)]
    while todo:
        cost, u = heapq.heappop(todo)
        if cost > d[u]:
            continue
        for v, w in rows[u].items():
            result = cost + w
            if result < d[v]:
                d[v] = result
                heapq.heappush(todo, (result, v))
    return d


def graph_for(case, n=1037):
    # A remote path can improve a vertex into the current bucket after it
    # won a future slot. Keep the last vertex isolated in every graph.
    rows = [{} for _ in range(n)]
    mid = n // 2
    if case == "chain":
        # Long diameter, repeated exact boundary crossings and a zero cycle.
        for i in range(n - 2):
            rows[i][i + 1] = (i % 4) * 4 if i % 5 else 16
        rows[mid + 1][mid] = 0
        rows[mid][mid + 1] = 0
    elif case == "promote":
        rows[0] = {1: 0, 3: 16, mid + 10: 16, n - 2: 16}
        rows[1] = {mid + 5: 0, 2: 0}
        rows[2] = {3: 1, n - 2: 0}
        rows[mid + 5] = {0: 0, mid + 10: 1, 3: 0}
        rows[mid + 10] = {mid + 11: 0, 4: 14}
        rows[3] = {2: 0, 4: 16}
        rows[4] = {mid + 11: 1}
    else:
        random = np.random.default_rng(72314)
        for i in range(n - 1):
            for v, w in random.integers([0, 0], [n - 1, 17], size=(8, 2)):
                rows[i][int(v)] = float(w)
        # Ties, repeated improvements, loops and incoming parallel paths.
        rows[0][0] = 0
        rows[0][1] = {"fraction": 0.125, "heavy": 17.0}.get(case, 16.0)
        if case == "zero":
            for row in rows:
                for v in row:
                    row[v] = 0
    ptr = np.r_[0, np.cumsum([len(row) for row in rows])]
    col = [v for row in rows for v in sorted(row)]
    weights = [row[v] for row in rows for v in sorted(row)]
    return rows, eg.gpu.from_csr(ptr, col, weights)


@contextmanager
def mode(value):
    key = "EGGPU_SSSP_TWO_BUCKET"
    old = os.environ.get(key)
    try:
        os.environ[key] = str(int(value))
        yield
    finally:
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old


def compare(s, name, rows, sources, eligible):
    queries = 0
    promotions = 0
    for source in sources:
        expected = dijkstra(rows, source)
        previous = None
        for enable in (False, True, True, False):
            with mode(enable):
                answer = s.query(name, "sssp", {"source": source})
            np.testing.assert_array_equal(answer.values, expected)
            metadata = answer.backend_metrics
            proof = metadata["sssp_two_bucket"]
            if proof["used"] != (enable and eligible) or proof["eligible"] != eligible:
                raise AssertionError(proof)
            if proof["additional_device_bytes"] or proof["vertices_promoted"] >= len(
                rows
            ):
                raise AssertionError(proof)
            if previous is None:
                previous = metadata["bucket_rounds"]
            if metadata["bucket_rounds"] != previous:
                raise AssertionError((name, metadata["bucket_rounds"], previous))
            if proof["used"] and proof["bucket_closures"] != previous:
                raise AssertionError(proof)
            promotions += proof["vertices_promoted"]
            queries += 1
    return queries, promotions


def check(width, case):
    ids = tuple(reversed(range(width)))
    rows, graph = graph_for(case)
    sources = (0, 16, len(rows) // 2 + 5, len(rows) - 1)
    results = {}
    good = case not in ("fraction", "heavy")
    base = eg.gpu.prepare(graph, weight="weight", devices=ids, graph_id="v0")
    with eg.gpu.Session.native({"v0": base}, devices=ids) as session:
        results["f64"] = compare(session, "v0", rows, sources, good)
        if case == "random":
            # Change eligibility twice in the same session. Revisit an old
            # snapshot to catch stale certificates or uncleared queue bits.
            for i, value in enumerate((0.125, 16), start=1):
                session.commit_weights(
                    f"v{i-1}",
                    f"v{i}",
                    base.updates([(0, 1, value)]),
                    storage="native_memory",
                )
                rows[0][1] = value
                results[f"v{i}"] = compare(session, f"v{i}", rows, (0,), i == 2)
            results["old"] = compare(session, "v0", rows, (0,), True)
    if case != "fraction":
        with tempfile.TemporaryDirectory() as root:
            path = write_partitioned_csr(
                graph, Path(root) / "input", devices=ids, graph_id="static"
            )
            with eg.gpu.Session.native_static({"static": path}, devices=ids) as static:
                results["u8"] = compare(static, "static", rows, sources, good)
    if case == "chain" and not all(value[1] for value in results.values()):
        raise AssertionError("Expected live promotions on the chain")
    return {"devices": list(ids), "case": case, "checks": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts", type=int, nargs="+", default=[1])
    args = parser.parse_args()
    if min(args.counts) < 1:
        parser.error("GPU counts must be positive")
    print(
        json.dumps(
            [
                check(width, case)
                for width in args.counts
                for case in ("promote", "zero", "random", "fraction", "heavy", "chain")
            ]
        )
    )


if __name__ == "__main__":
    main()
