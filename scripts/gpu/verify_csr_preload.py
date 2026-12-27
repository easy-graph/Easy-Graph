"""Check exact preloaded CSR admission, retained columns and edit invalidation."""

import argparse
import gc
import hashlib
import json

from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import easygraph as eg

from easygraph.gpu import _compact
from easygraph.gpu import _cooperative
from easygraph.gpu import _reciprocal


def fixture(narrow):
    n = 1200001 if narrow else 131073
    if narrow:
        jumps = np.array([1, 119, 9259], dtype="i4")
    else:
        jumps = np.r_[np.arange(1, 31, dtype="i4"), np.array([127, 8191], dtype="i4")]
    steps = np.r_[jumps, -jumps, np.int32(0)]
    r = np.arange(n + 1, dtype="i4") * len(steps)
    c = (np.arange(n, dtype="i4")[:, None] + steps) % n
    c.sort(axis=1)
    return r, c.ravel(), len(steps)


def check_bfs(g, devices, reference):
    active = _cooperative.current()
    key = active.state(g).key
    cache = active.cache
    assert not cache.history
    assert all(k[-1] == "forward.i32" for k in cache.entries), list(cache.entries)
    # Keep the original columns alive so a re-upload cannot recycle their addresses.
    retained = {}
    for d in devices:
        retained[d] = cache.borrow_topology(key, d, "forward.i32")
        assert retained[d] is not None, f"Missing forward.i32 on device {d} before BFS"
    pointers = {d: (row.data.ptr, col.data.ptr) for d, (row, col) in retained.items()}

    # Borrowing a column itself counts as a hit. Measure only the actual query.
    hits = eg.gpu.cache_info()["hits"]
    batch = g.run(["bfs"], source=0, cycles=1)
    assert batch.steps[0].backend == "cooperative" and batch.steps[0].devices == devices
    np.testing.assert_array_equal(batch.last("bfs"), reference)
    assert batch.cache["hits"] > hits
    for d in devices:
        pair = cache.borrow_topology(key, d, "forward.i32")
        assert pair is not None, f"Missing forward.i32 on device {d} after BFS"
        assert (pair[0].data.ptr, pair[1].data.ptr) == pointers[
            d
        ], f"Changed forward.i32 on device {d} during BFS"
    return batch


def check(devices, narrow, quick):
    r, c, degree = fixture(narrow)
    n = len(r) - 1
    expected = (degree + 1, n * (degree + 1) ** 2, 0)
    template = csr_matrix((np.ones(len(c), dtype="u1"), c, r), shape=(n, n))
    reference = dijkstra(template, indices=0, unweighted=True)
    # On this ring, distances from 1 are a rotation of distances from 0.
    # A free edge in both directions lets either source use the shorter path.
    edited = np.minimum(reference, np.roll(reference, 1))
    target = int(c[2])
    proof = hashlib.sha256(reference).hexdigest()
    descriptors = [None, "u1", "f8"] if quick else [None, *_reciprocal._TYPES]
    for desc in descriptors:
        weights = None if desc is None else np.ones(len(c), dtype=desc)
        if desc in ("f4", "f8"):
            # Different representations of zero are equal.
            weights[1] = -0.0
            weights[r[1]] = 0.0
        with eg.gpu.use(devices=devices):
            before = eg.gpu.last_execution()
            with patch.object(
                _compact,
                "_symmetric",
                side_effect=AssertionError("unexpected CPU check"),
            ), patch.object(_reciprocal, "_check", wraps=_reciprocal._check) as verify:
                g = eg.gpu.from_csr(r, c, weights, directed=False, preload="bfs")
            assert verify.call_count == 1 and verify.call_args.args[2] == devices[0]
            assert g._summary == expected and g._loops == n, (g._summary, expected)
            assert eg.gpu.last_execution() is before
            assert eg.gpu.cache_info()["hits"] > 0  # Preload reused the verified CSR.
            if weights is not None:
                weights[2] = 0
                assert g[0][target]["weight"] == 1
            batch = check_bfs(g, devices, reference)
            if desc == "u1":
                g.update_weights([(0, 1, 0)])
                assert weights[1] == weights[r[1]] == 1
                result = g.run([("sssp", {"sources": [0, 1]})], cycles=1)
                assert result.steps[0].backend == "cooperative"
                paths = result.last("sssp")
                assert paths.shape == (2, n) and paths[0, target] == 1
                assert paths[0, 1] == paths[1, 0] == 0
                for row in paths:
                    np.testing.assert_array_equal(row, edited)
                np.testing.assert_array_equal(batch.last("bfs"), reference)
            print(
                json.dumps(
                    dict(
                        n=n,
                        degree=degree,
                        desc=desc,
                        devices=devices,
                        sha=proof,
                        loops=g._loops,
                        summary=g._summary,
                    )
                ),
                flush=True,
            )
        gc.collect()

    def reject(col, weights, reason):
        with eg.gpu.use(devices=devices):
            try:
                eg.gpu.from_csr(r, col, weights, directed=False, preload="bfs")
            except ValueError as e:
                assert reason in str(e), str(e)
            else:
                raise AssertionError("accepted invalid input")
            assert eg.gpu.cache_info()["bytes"] == 0

    # Change one edge without changing either triangle's size.
    altered = c.copy()
    i = 1 if narrow else 30
    assert altered[i] + 1 < altered[i + 1]
    altered[i] += 1
    reject(altered, None, "symmetric")
    # Keep the same number of arcs but replace a loop by a lower edge.
    altered = c.copy()
    altered[-degree:] = np.sort(np.r_[c[-degree:-1], np.int32(2 if narrow else 44)])
    reject(altered, None, "symmetric")
    altered = c.copy()
    altered[-1] = n
    reject(altered, None, "sorted")
    costs = np.ones(len(c), dtype="f8")
    costs[1] = np.nextafter(1.0, 2.0)
    reject(c, costs, "matching reverse weights")
    with eg.gpu.use(devices=devices, cache_bytes=0):
        with patch.object(
            _reciprocal, "_check", side_effect=AssertionError("exceeded budget")
        ):
            g = eg.gpu.from_csr(r, c, directed=False, preload="bfs")
            assert g._summary == expected and eg.gpu.cache_info()["bytes"] == 0
    with eg.gpu.use(devices=devices):
        costs = np.ones(len(c), dtype="u1")
        g = eg.gpu.from_csr(r, c, costs, directed=False, preload=True)
        assert any(
            k[-1] == ("forward.weights", "u1", None)
            for k in _cooperative.current().cache.entries
        )
        run = g.run("w1", source=0, cycles=1)
        assert len(run.steps) == 4 and all(
            step.backend == "cooperative" for step in run.steps
        )
        assert np.abs(run.last("pr") - 1 / n).sum() < 1e-6
        np.testing.assert_array_equal(run.last("bfs"), reference)
        np.testing.assert_array_equal(run.last("wcc"), np.zeros(n))
        first = run.last("sssp")
        np.testing.assert_array_equal(first[0], reference)
        g.update_weights([(0, 1, 0)])
        result = g.run([("sssp", {"sources": [0]})], cycles=1)
        assert result.steps[0].backend == "cooperative"
        second = result.last("sssp")
        assert second[0, 1] == 0 and first[0, 1] == 1
        np.testing.assert_array_equal(second, edited[None, :])
        np.testing.assert_array_equal(first[0], reference)
        print(
            json.dumps(
                dict(
                    n=n,
                    degree=degree,
                    desc="edit",
                    devices=devices,
                    sha=proof,
                    before=int(first[0, 1]),
                    after=int(second[0, 1]),
                    rejected=4,
                    workflow="w1",
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices", nargs="+", type=int, required=True)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    ids = tuple(a.devices)
    if not __debug__ or min(ids) < 0 or len(set(ids)) != len(ids):
        p.error("Use distinct CUDA ordinals and enable assertions")
    import cupy as cp

    with ExitStack() as stack:
        streams = {}
        for d in ids:
            stack.enter_context(cp.cuda.Device(d))
            streams[d] = stack.enter_context(cp.cuda.Stream(non_blocking=True))
        for narrow in (False, True):
            check(ids, narrow, a.quick)
            for d, stream in streams.items():
                with cp.cuda.Device(d):
                    assert cp.cuda.get_current_stream().ptr == stream.ptr
