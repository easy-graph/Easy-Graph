"""Verify WCC at the resident CUDA grid boundaries and across edits.

SciPy supplies an independent weak partition, canonicalized by minimum node.
No CUDA hardware is needed for --check-inputs. Use an allocated logical
device with cooperative launch to require the optimized path.
"""

import argparse
import json
import os

from unittest.mock import patch

import numpy as np

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

import easygraph as eg


LOW = 4096
HIGH = 1 << 18
LIMIT = 1 << 22


def fixtures():
    for n in (LOW - 1, LOW, LOW + 1, 75879, HIGH - 1, HIGH):
        a = np.arange(n - 9, dtype=np.int32)
        # Five bands, nine isolates and a late bridge between two bands.
        band = (len(a) + 4) // 5
        b = np.minimum(a + 1, (a // band + 1) * band - 1).clip(max=a.size - 1)
        origin = band // 2
        tail = band + 7
        if n % 2:
            row, col = b, a
        else:
            row, col = a, b
        row = np.r_[row, a[::7], np.full(5, origin)]
        col = np.r_[col, a[::7], 0, 1, 2, 3, tail]
        mat = csr_matrix((np.ones(len(row), dtype="u1"), (row, col)), shape=(n, n))
        mat.data.fill(1)
        if len(mat[origin].indices) <= 2 or mat[origin].indices[-1] != tail:
            raise AssertionError("Missing late bridge")
        yield "bands", mat, True, 13
        if n in (LOW, 75879, HIGH - 1):
            rev = mat.maximum(mat.T)
            rev.sort_indices()
            yield "reverse", rev, False, 13
    n = LOW + 1
    yield "isolates", csr_matrix((n, n), dtype="u1"), True, n
    for n in (LOW + 3, HIGH - 3):
        edges = np.arange(1, n - 1, dtype="i4")
        mid = n // 2
        row = np.where(edges < mid, 0, n - 1)
        matrix = csr_matrix(
            (np.ones(edges.size, dtype="u1"), (row, edges)), shape=(n, n)
        )
        yield "hubs", matrix, True, 2
    for entries in (LIMIT - 1, LIMIT):
        ptr = np.minimum(np.arange(LOW + 1, dtype="i4") * 1024, entries)
        col = np.arange(entries, dtype="i4") % 1024
        yield (
            "dense",
            csr_matrix((np.ones(entries, dtype="u1"), col, ptr), shape=(LOW, LOW)),
            True,
            1,
        )


def reference(matrix, directed, expected):
    n = matrix.shape[0]
    count, groups = connected_components(matrix, directed=directed, connection="weak")
    minimum = np.full(count, n, dtype=np.int32)
    np.minimum.at(minimum, groups, np.arange(n, dtype=np.int32))
    if count != expected:
        raise AssertionError((count, expected))
    return minimum[groups]


def result(graph, device, mode, expected, local):
    import cupy as cp

    step = eg.gpu.run(graph, ["wcc"], output=mode, cycles=1).steps[0]
    if (
        step.backend != "cooperative"
        or tuple(step.devices) != (device,)
        or ((step.solver == "resident union-find") != local)
    ):
        raise AssertionError((mode, step.backend, step.devices, step.solver, local))
    arr = step.value
    if mode == "python":
        rebuilt = np.full(len(expected), -1, dtype="i4")
        total = 0
        for group in arr:
            indices = list(group)
            rebuilt[indices] = min(indices)
            total += len(indices)
        if total != len(expected):
            raise AssertionError(total)
        arr = rebuilt
    if mode == "cupy":
        if arr.device.id != device or step.output_path != "device":
            raise AssertionError((arr.device.id, step.output_path))
        np.testing.assert_array_equal(cp.asnumpy(arr), expected)
    else:
        np.testing.assert_array_equal(arr, expected)
    return arr


def run(args):
    for name, mat, directed, count in fixtures():
        n = mat.shape[0]
        g = eg.gpu.from_csr(mat, directed=directed)
        expected = reference(mat, directed, count)
        local = LOW <= n < HIGH and mat.nnz < LIMIT
        report = {
            "case": name,
            "nodes": n,
            "arcs": mat.nnz,
            "groups": count,
            "directed": directed,
        }
        if not args.check_inputs:
            import cupy as cp

            saved = []
            with eg.gpu.use(devices=(args.device,)):
                for enable in (False, True):
                    with patch.dict(
                        os.environ, {"EGGPU_WCC_LOCAL_GRID": str(int(enable))}
                    ):
                        saved.append(
                            result(g, args.device, "array", expected, enable and local)
                        )
                with patch.dict(os.environ, {"EGGPU_WCC_LOCAL_GRID": "1"}):
                    if mat.nnz:
                        i = int(np.searchsorted(mat.indptr, 1) - 1)
                        g.update_weights([(i, int(mat.indices[0]), 7)])
                    saved.append(result(g, args.device, "cupy", expected, local))
                    if n < 5000:
                        result(g, args.device, "python", expected, local)
            for arr in saved:
                np.testing.assert_array_equal(cp.asnumpy(arr), expected)
            report.update(local=local, device=args.device, after_close=len(saved))
        print(json.dumps(report), flush=True)
    if not args.check_inputs:
        # A mutable public graph must invalidate the retained CSR on insertion.
        g = eg.DiGraph()
        g.add_nodes_from(range(LOW))
        g.add_edges_from([(1, 0), (1, 2), (4, 3)])
        expected = np.arange(LOW, dtype="i4")
        expected[:3] = 0
        expected[4] = 3
        with patch.dict(os.environ, {"EGGPU_WCC_LOCAL_GRID": "1"}), eg.gpu.use(
            devices=(args.device,)
        ):
            old = result(g, args.device, "array", expected, True)
            newer = expected.copy()
            g.add_edge(4, 1)
            newer[:5] = 0
            result(g, args.device, "python", newer, True)
            g.remove_edge(4, 1)
            result(g, args.device, "cupy", expected, True)
        np.testing.assert_array_equal(old, expected)
        print(json.dumps({"mutable": 3, "device": args.device}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--check-inputs", action="store_true")
    run(parser.parse_args())
