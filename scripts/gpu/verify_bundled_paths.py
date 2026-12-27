"""Verify all optional wheel path kernels and their source alternatives.

Run on an idle CUDA device with --devices 0, or on two with --devices 1,0.
Use --require-bundle to reject wheels that only provide the NVRTC source.
"""
import argparse
import json

import numpy as np

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def fixture():
    # Two hubs share many neighbors. There are skewed rows, empty rows,
    # ties, a directed cycle, self-loops and an unreachable component.
    n = 2051
    ptr = [0]
    col = []
    for u in range(n):
        edges = set()
        if u == 0:
            edges.update(range(1, 514))
        if u == 1:
            edges.update(range(2, 258))
        if u < n - 9:
            edges.update(((u + 1) % (n - 9), (u + 101) % (n - 9)))
            if u % 17 == 0:
                edges.add(u)
        elif u < n - 1:
            edges.add(n - 2)
        col.extend(sorted(edges))
        ptr.append(len(col))
    rng = np.random.default_rng(43)
    weights = rng.integers(1, 17, len(col), dtype=np.uint8)
    return csr_matrix(
        (weights, np.asarray(col, np.int32), np.asarray(ptr, np.int32)), shape=(n, n)
    )


def reference(graph, part, total, weighted):
    matrix = graph.copy()
    length = int(matrix.indptr[1])
    start, stop = length * part // total, length * (part + 1) // total
    matrix.data[:start] = 0
    matrix.data[stop:length] = 0
    matrix.eliminate_zeros()
    return dijkstra(matrix, directed=True, indices=0, unweighted=not weighted)


def check(cp, device, require):
    from easygraph.gpu import _bounded_paths
    from easygraph.gpu import _buckets
    from easygraph.gpu import _bundled_paths
    from easygraph.gpu import _frontier
    from easygraph.gpu._cooperative_cuda import cooperative_grid

    graph = fixture()
    n, m = graph.shape[0], graph.nnz
    reverse = graph.T.tocsr()
    row, col, data = map(cp.asarray, (graph.indptr, graph.indices, graph.data))
    incoming = (cp.asarray(reverse.indptr), cp.asarray(reverse.indices), np.uint64(0))
    expected = {
        (part, total, w): reference(graph, part, total, w)
        for part, total in ((0, 1), (0, 2), (1, 2))
        for w in (False, True)
    }
    counts = {"symbols": 0, "bundled": 0, "checks": 0, "device": device}

    def probe(kernel, args, words, weighted, *extra):
        counts["symbols"] += 1
        engines = [kernel]
        if isinstance(kernel, _bundled_paths._SelectedKernel):
            if kernel._current() is not kernel.source:
                counts["bundled"] += 1
                engines.append(kernel.source)
        assert not require or len(engines) == 2
        for engine in engines:
            # Leave guards around the public queue size. The first
            # frontier may overflow the sparse Dial bin.
            for part, total in ((0, 1), (0, 2), (1, 2)):
                blocks = cooperative_grid(engine, 4, 2)
                out = cp.empty(n, dtype=cp.float64 if weighted else cp.uint32)
                work = cp.full(words + 32, -7, dtype=cp.int32)
                engine(
                    (blocks,),
                    (128,),
                    (
                        *args,
                        out,
                        work[16:-16],
                        np.int32(n),
                        np.int32(0),
                        np.int32(part),
                        np.int32(total),
                        *map(np.uint32, extra),
                    ),
                )
                got = out.get().astype(float)
                if not weighted:
                    got[got == 2**32 - 1] = np.inf
                np.testing.assert_array_equal(got, expected[part, total, weighted])
                assert np.all(work[:16].get() == -7) and np.all(work[-16:].get() == -7)
                counts["checks"] += 1

    for bitmap, lanes, bits, pull in (
        (0, 8, 8, 0),
        (1, 4, 6, 0),
        (1, 4, 6, 1),
        (1, 2, 6, 0),
        (1, 2, 6, 1),
        (1, 8, 7, 1),
        (1, 4, 5, 0),
        (1, 8, 8, 1),
    ):
        kernel = _frontier._kernel(
            False, False, False, True, False, bitmap, lanes, False, bits, pull
        )
        words = 2 * (n + (m >> bits)) + 3 + (bitmap + pull) * ((n + 31) >> 5)
        topology = (row, col) + (incoming if pull else ())
        probe(kernel, (*topology, np.uint64(0)), words, False, 0)
    kernel = _frontier._kernel(True, False, True, True, False, False, 8)
    probe(kernel, (row, col, data), 4 * n + 2 * (m >> 8) + 3, True, 0)
    for bits, bitmap in ((6, False), (7, False), (8, False), (8, True)):
        kernel = _bounded_paths.kernel(False, bits, bitmap)
        words = _bounded_paths.queue_size(n, m, bits, bitmap)
        probe(kernel, (row, col, data), words, True, 0)
    for short in (False, True):
        head = np.uint64(0)
        if short:
            head = cp.zeros(4 * n + (n >> 4) + 1, dtype=cp.uint32)
            _buckets._pack()(
                ((n + 255) // 256,),
                (256,),
                (row, col, data, np.uint32(n), np.uint32(1), head),
            )
        kernel = _buckets.kernel(False, short)
        probe(kernel, (row, col, head, data), 3 * n + 8, True, 64, int(short))
    assert counts["symbols"] == 15 and counts["checks"] == 3 * (15 + counts["bundled"])
    return counts


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    import cupy as cp

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", default="0")
    parser.add_argument("--require-bundle", action="store_true")
    args = parser.parse_args()
    ids = tuple(int(s) for s in args.devices.split(","))
    assert ids and len(set(ids)) == len(ids)
    assert all(0 <= d < cp.cuda.runtime.getDeviceCount() for d in ids)
    before = cp.cuda.runtime.getDevice()
    for device in ids:
        with cp.cuda.Device(device), cp.cuda.Stream(non_blocking=True):
            print(json.dumps(check(cp, device, args.require_bundle), sort_keys=True))
        assert cp.cuda.runtime.getDevice() == before


if __name__ == "__main__":
    main()
