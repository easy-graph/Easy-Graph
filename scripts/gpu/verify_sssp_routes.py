"""Verify two-GPU shortest paths against SciPy across wire formats and query reuse."""

import argparse
import hashlib
import json
import os
import tempfile

from pathlib import Path
from unittest.mock import patch

import numpy as np

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import easygraph as eg

from easygraph.gpu.io import write_partitioned_csr


def make(case):
    # Exact row split. Force competing minima, many-to-one writes to one
    # remote target and a large frontier between two tiny frontiers.
    half = 65543 if case == "switch" else 1031
    n = 2 * half
    x = np.arange(1, half - 1, dtype=np.int32)
    root = np.zeros_like(x)
    one = np.ones_like(x)
    edges = [(root, x, one), (x, root, one)]
    if case != "separate":
        edges += [(x, half + x, (x * 5) % 17), (x, half + root, (x * 7) % 17)]
        if case != "one_way":
            edges += [
                (half + root, half + x, one),
                (half + x, root, (x + 1) % 17),
                (half + x, x, (x * 3) % 17),
            ]
        # In one_way the second half has no outgoing edges.
        edges += [(root[:1], root[:1] + half, 16 * one[:1])]
    else:
        edges += [(half + root, half + x, one), (half + x, half + root, one)]
    if case == "zero":
        edges = [(i, j, np.zeros_like(v)) for i, j, v in edges]
    src, dst, cost = (np.concatenate(a) for a in zip(*edges))
    cost = cost.astype(np.float64)
    if case == "fraction":
        cost[0] = 0.25
    elif case == "heavy":
        cost[len(cost) // 2] = 17.0
    matrix = csr_matrix((cost, (src, dst)), shape=(n, n))
    matrix.sort_indices()
    assert matrix.nnz == len(cost)
    graph = eg.gpu.from_csr(matrix.indptr, matrix.indices, matrix.data)
    return graph, matrix


def sources(matrix):
    return (0, matrix.shape[0] // 2, matrix.shape[0] - 1)


def check(case, compact, devices):
    graph, matrix = make(case)
    rows = []
    with tempfile.TemporaryDirectory() as directory:
        if compact:
            path = write_partitioned_csr(
                graph, Path(directory) / "input", devices=devices, graph_id="g"
            )
            owner = eg.gpu.Session.native_static({"g": path}, devices=devices)
        else:
            prepared = eg.gpu.prepare(
                graph, weight="weight", devices=devices, graph_id="g"
            )
            owner = eg.gpu.Session.native({"g": prepared}, devices=devices)
        held = None
        with owner as session:
            for src in sources(matrix):
                expected = dijkstra(matrix, directed=True, indices=src)
                # Alternate path changes without rebuilding the input, including
                # from an empty or entirely different frontier on the same GPU.
                for mode in ("touched", "scan", "ordered", "auto", "touched"):
                    with patch.dict(os.environ, {"EGGPU_SSSP_ROUTES": mode}):
                        result = session.query("g", "sssp", {"source": src})
                    data = result.backend_metrics
                    value = result.values
                    assert not value.flags.writeable and value.flags.owndata
                    np.testing.assert_array_equal(value, expected)
                    if held is None:
                        held = (value, expected)
                    valid = case not in ("fraction", "heavy")
                    wanted = mode if valid else "scan"
                    assert data["sssp_route_mode"] == wanted, (
                        case,
                        mode,
                        compact,
                        data["sssp_route_mode"],
                    )
                    touched = [
                        r["sssp_touched_route_rounds"] for r in data["per_device"]
                    ]
                    slots = [
                        r["sssp_route_scan_slots_avoided"] for r in data["per_device"]
                    ]
                    assert len(touched) == len(slots) == 2
                    assert all(bool(k) == bool(v) for k, v in zip(touched, slots))
                    if case == "one_way" and src != 0:
                        assert touched == slots == [0, 0]
                        assert data["logical_relaxation_messages"] == 0
                        assert data["payload_transfer_bytes"] == 0
                    elif wanted in ("scan", "ordered") or case == "separate":
                        assert not any(touched)
                    elif case == "one_way" and wanted == "touched":
                        # Only the root and then its local neighbors can send.
                        assert touched == [2, 0]
                        assert slots == [2 * (matrix.shape[0] // 2 - 1), 0]
                    elif wanted == "touched" or case == "switch":
                        assert any(touched)
                    if case == "switch" and src == 0 and mode == "auto":
                        # Rank 0 packs the root sparsely and scans its dense wave.
                        assert touched[0] == 1
                    rows.append(
                        {
                            "case": case,
                            "compact": compact,
                            "mode": mode,
                            "source": src,
                            "wire": data["wire_encoding"],
                            "effective": wanted,
                            "touched": touched,
                            "avoided_slots": slots,
                            "messages": data["logical_relaxation_messages"],
                            "sha": hashlib.sha256(value).hexdigest(),
                        }
                    )
    np.testing.assert_array_equal(*held)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-inputs", action="store_true")
    p.add_argument(
        "--reverse",
        action="store_true",
        help="Place the first partition on logical device 1",
    )
    args = p.parse_args()
    devices = (1, 0) if args.reverse else (0, 1)
    cases = ("switch", "zero", "one_way", "separate", "fraction", "heavy")
    records = []
    for case in cases:
        if args.check_inputs:
            graph, matrix = make(case)
            results = dijkstra(matrix, indices=list(sources(matrix)))
            assert results.shape == (3, len(graph))
            reachable = np.count_nonzero(np.isfinite(results), axis=1).tolist()
            assert reachable[-1] == 1
            if case == "one_way":
                assert reachable == [len(graph) - 2, 1, 1]
            records.append(
                {
                    "case": case,
                    "n": len(graph),
                    "m": matrix.nnz,
                    "reachable": reachable,
                }
            )
            continue
        for compact in (True, False):
            if case == "fraction" and compact:
                continue
            records.extend(check(case, compact, devices))
    print(json.dumps(records, allow_nan=False))


if __name__ == "__main__":
    main()
