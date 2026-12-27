"""Build independent SciPy reference answers for one published ICDE graph.

Run in a CPU-only environment. Neither EasyGraph nor a vendor runtime is
imported. Graphs with two orientations are stored with both sets of arcs.
The optional PageRank vector is an ordinary NumPy file without pickles.
"""

import argparse
import hashlib
import json

from pathlib import Path

import numpy as np
import scipy

from scipy.sparse import csgraph
from scipy.sparse import csr_matrix


def digest(x, dtype):
    return hashlib.sha256(np.ascontiguousarray(x, dtype=dtype)).hexdigest()


def _weak_ids(matrix):
    count, labels = csgraph.connected_components(
        matrix, directed=True, connection="weak"
    )
    n = len(labels)
    leaders = np.full(count, n, dtype=np.int32)
    np.minimum.at(leaders, labels, np.arange(n, dtype=np.int32))
    return int(count), leaders[labels]


def component_labels(matrix, *, chunk_arcs=1 << 28):
    """Bound SciPy's temporary transpose, including on the Twitter graph.

    Preserve the global row numbers even if a slice splits a hub. Within
    a weak component we can replace all its edges with links to its lowest
    ID. Such a star connects exactly the original members. The union of
    two star forests therefore induces the connectivity of both slices.
    The original CSR and its weight column stay untouched.
    """
    if chunk_arcs <= 0:
        raise ValueError("chunk_arcs must be positive")
    n = matrix.shape[0]
    if matrix.nnz <= chunk_arcs:
        count, result = _weak_ids(matrix)
    else:
        result = None
        for first in range(0, matrix.nnz, chunk_arcs):
            stop = min(first + chunk_arcs, matrix.nnz)
            ptr = np.clip(matrix.indptr, first, stop)
            ptr -= first
            part = csr_matrix(
                (matrix.data[first:stop], matrix.indices[first:stop], ptr),
                shape=matrix.shape,
                copy=False,
            )
            count, current = _weak_ids(part)
            del part, ptr
            if result is None:
                result = current
                continue
            cols = np.column_stack((result, current)).ravel()
            size = np.int64 if 2 * n >= (1 << 31) else np.int32
            offsets = np.arange(0, 2 * n + 1, 2, dtype=size)
            forest = csr_matrix(
                (np.ones(2 * n, dtype=np.uint8), cols, offsets),
                shape=matrix.shape,
            )
            count, result = _weak_ids(forest)
            del forest, cols, offsets, current
    return count, result


def components(matrix, *, chunk_arcs=1 << 28):
    count, result = component_labels(matrix, chunk_arcs=chunk_arcs)
    return {"check": count, "sha": digest(result, "<i4")}


def paths(matrix, source, unweighted):
    values = csgraph.dijkstra(
        matrix, indices=source, directed=True, unweighted=unweighted
    )
    if values[source] != 0 or np.isnan(values).any() or np.any(values < 0):
        raise ValueError("Invalid reference distances")
    return {"check": int(np.isfinite(values).sum()), "sha": digest(values, "<f8")}


def rank(matrix, tolerance=1.0e-9):
    """Use the unweighted fixed point, including uniform dangling mass."""
    n = matrix.shape[0]
    ones = np.ones(matrix.nnz, dtype=np.float64)
    transpose = csr_matrix(
        (ones, matrix.indices, matrix.indptr), shape=matrix.shape, copy=False
    ).T
    degree = np.diff(matrix.indptr)
    dangling = degree == 0
    degree[dangling] = 1
    x = np.full(n, 1.0 / n, dtype=np.float64)
    for iteration in range(1, 301):
        y = transpose @ (x / degree)
        y *= 0.85
        y += (0.15 + 0.85 * x[dangling].sum()) / n
        residual = float(np.abs(x - y).sum())
        if residual <= tolerance:
            # The residual is evaluated at x, not at the next iterate.
            if not np.isfinite(x).all() or abs(x.sum() - 1) > 1.0e-8 or np.any(x < 0):
                raise ValueError("Invalid PageRank distribution")
            return x, {
                "check": residual,
                "sha": digest(x, "<f8"),
                "evaluations": iteration,
                "mass": float(x.sum()),
                "damping": 0.85,
            }
        x = y
    raise ValueError("Reference PageRank did not converge")


def main():
    from icde_inputs import read_dataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--source", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-rank", type=Path)
    args = parser.parse_args()
    if args.output.exists() or (args.save_rank is not None and args.save_rank.exists()):
        parser.error("Choose new output paths")
    if args.save_rank and args.save_rank.resolve() == args.output.resolve():
        parser.error("Use separate paths for JSON and NumPy output")
    (row, col, weight), manifest = read_dataset(args.dataset)
    n = len(row) - 1
    if not 0 <= args.source < n:
        parser.error("Source is outside the graph")
    matrix = csr_matrix((weight, col, row), shape=(n, n), copy=False)
    records = {}
    for op in ("bfs", "sssp", "wcc", "pr"):
        if op in ("bfs", "sssp"):
            records[op] = paths(matrix, args.source, op == "bfs")
        elif op == "wcc":
            records[op] = components(matrix)
        else:
            vector, records[op] = rank(matrix)
            if args.save_rank:
                with args.save_rank.open("xb") as out:
                    np.save(out, vector.astype("<f8", copy=False), allow_pickle=False)
        print(manifest["graph"], op, records[op]["check"], flush=True)
    payload = {
        "manifest": manifest,
        "source": args.source,
        "scipy": scipy.__version__,
        "numpy": np.__version__,
        "answers": records,
    }
    with args.output.open("x", encoding="utf-8") as out:
        print(json.dumps(payload, allow_nan=False, indent=2), file=out)


if __name__ == "__main__":
    main()
