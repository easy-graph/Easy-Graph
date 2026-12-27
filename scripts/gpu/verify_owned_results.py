"""Check native output ownership on both sides of the large-array threshold.

The input is a weighted star plus one isolated vertex. Independent closed
forms include the mass returned by the dangling PageRank vertex. Keep all
results alive across the next call and session close.
"""

import argparse
import json
import os

from unittest.mock import patch

import numpy as np

import easygraph as eg


THRESHOLD = 1 << 20
ALPHA = 0.5


def fixture(n):
    k = n - 2
    leaves = np.arange(1, k + 1, dtype=np.int32)
    weights = (1 + leaves % 7).astype(np.float64)
    ptr = np.r_[0, k + np.arange(k + 1, dtype=np.int32), 2 * k]
    col = np.r_[leaves, np.zeros(k, dtype=np.int32)]
    costs = np.r_[weights, weights]
    csr = eg.gpu.from_csr(ptr, col, costs, directed=False)
    isolated = (1 - ALPHA) / (n - ALPHA)
    hub = isolated * (1 + ALPHA * k) / (1 - ALPHA**2)
    equal = np.full(k, isolated + ALPHA * hub / k)
    weighted = isolated + ALPHA * hub * weights / weights.sum()
    expected = {
        "bfs": np.r_[0.0, np.ones(k), np.inf],
        "sssp": np.r_[0.0, weights, np.inf],
        "wcc": np.r_[np.zeros(k + 1), float(n - 1)],
        "pr": np.r_[hub, equal, isolated],
        "weighted_pr": np.r_[hub, weighted, isolated],
    }
    return csr, expected, (ptr, col, costs)


def check_inputs(n):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.csgraph import dijkstra

    _, expected, (ptr, col, costs) = fixture(n)
    x = csr_matrix((costs, col, ptr), shape=(n, n))
    for op in ("sssp", "bfs"):
        paths = dijkstra(x, indices=0, unweighted=op == "bfs")
        np.testing.assert_array_equal(paths, expected[op])
    count, label = connected_components(x)
    if count != 2:
        raise AssertionError(count)
    np.testing.assert_array_equal(
        np.where(label == label[0], 0, n - 1), expected["wcc"]
    )
    for key in ("weighted_pr", "pr"):
        if key == "pr":
            x.data.fill(1)
        y = expected[key]
        sums = np.asarray(x.sum(axis=1)).ravel()
        step = (
            ALPHA * (x.T @ (y / np.maximum(1, sums)))
            + (1 - ALPHA + ALPHA * y[sums == 0].sum()) / n
        )
        if abs(float(y.sum()) - 1) > 1e-10 or np.linalg.norm(step - y, 1) > 1e-10:
            raise AssertionError(key)
    return {"nodes": n, "checked": list(expected)}


def check(count, n, require):
    data, expected, _ = fixture(n)
    devices = tuple(range(count))
    base = data.prepare(graph_id="star", devices=devices)
    views = {"star": base, "edges": base.topology(graph_id="edges")}
    old = []
    observations = []
    with eg.gpu.Session.native(views, devices=devices) as session:
        for op in expected:
            params = {}
            if op in ("pr", "weighted_pr"):
                params = {"alpha": ALPHA, "tolerance_l1": 1e-9}
            if op in ("bfs", "sssp"):
                params = {"source": 0}
            key = "star" if op in ("sssp", "weighted_pr") else "edges"
            for policy, host_cap in (("portable", "2"), ("auto", "1"), ("auto", "2")):
                with patch.dict(
                    os.environ,
                    {"EGGPU_HOST_RESULT": policy, "EGGPU_HOST_PLAN_THREADS": host_cap},
                ):
                    record = session.query(key, op, params)
                values = record.values
                stats = record.backend_metrics
                if not (
                    values.shape == (n,)
                    and values.dtype == np.float64
                    and values.flags.owndata
                    and values.base is None
                    and not values.flags.writeable
                    and stats["private_output_adopted"]
                ):
                    raise AssertionError((op, policy, "ownership"))
                if any(np.shares_memory(values, array) for _, array in old):
                    raise AssertionError("Overlapping published arrays")
                old.append((op, values))
                started = stats["host_output_population_started"]
                size = stats["host_output_populated_bytes"]
                eligible = policy == "auto" and host_cap == "2" and n >= THRESHOLD
                if op == "wcc" and stats["wcc_checked_exceptions"]:
                    # A star with one isolate has exactly one nonzero label.
                    if not (
                        count == 1
                        and policy == "auto"
                        and n >= 65536
                        and stats["wcc_sampled_forest"]
                        and stats["wcc_output_nonzero_labels"] == 1
                        and stats["wcc_compact_output"]
                        and stats["wcc_output_d2h_bytes"] == 12
                        and stats["wcc_output_logical_bytes"] == values.nbytes
                        and stats["wcc_output_d2h_copies"] == 2
                        and stats["wcc_zero_check_overlap_requested"] == eligible
                    ):
                        raise AssertionError("Unexpected exception packet")
                    # A fresh zero-filled column is checked before scattering.
                    # Writable page population would defeat sparse output.
                    eligible = False
                if (
                    size
                    and not started
                    or not 0 <= size <= values.nbytes
                    or started
                    and not eligible
                    or (require and eligible and not started)
                ):
                    raise AssertionError((op, policy, host_cap, started, size))
                observations.append([op, policy, host_cap, started, size])
    for op, arr in old:
        if op in ("pr", "weighted_pr"):
            if not np.linalg.norm(arr - expected[op], 1) <= 5e-9:
                raise AssertionError(op)
        else:
            np.testing.assert_array_equal(arr, expected[op])
    return {
        "nodes": n,
        "devices": devices,
        "verified_after_close": len(old),
        "pages": observations,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-inputs", action="store_true")
    p.add_argument("--counts", type=int, nargs="+", default=[1])
    p.add_argument(
        "--require-lookahead",
        action="store_true",
        help="Require Linux with MADV_POPULATE_WRITE and at least two host threads",
    )
    a = p.parse_args()
    sizes = (1027, THRESHOLD + 17)
    records = (
        [check_inputs(n) for n in sizes]
        if a.check_inputs
        else [check(count, n, a.require_lookahead) for count in a.counts for n in sizes]
    )
    print(json.dumps(records, allow_nan=False))


if __name__ == "__main__":
    main()
