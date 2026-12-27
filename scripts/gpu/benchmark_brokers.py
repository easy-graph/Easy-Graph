"""Check and time the EP-U pipeline (Q7) against an independent igraph run.

Pass --reference-only to check the projection and compute the reference
without using a GPU. Timed runs use either the public shared-input workflow
or a control that builds a fresh CSR graph at each of its three stages.
"""

import argparse
import hashlib
import json
import statistics
import time

from pathlib import Path

import numpy as np

from benchmark_idle import add_wait
from benchmark_idle import check_devices
from benchmark_idle import ready
from icde_inputs import read_dataset
from scipy.sparse import csr_matrix

import easygraph as eg

from easygraph._version import DISTRIBUTION
from easygraph._version import __version__


def projection(folder):
    (row, col, _), manifest = read_dataset(folder)
    if manifest["graph"] != "EP":
        raise ValueError("Supply the EP directory")
    n = len(row) - 1
    matrix = csr_matrix((np.ones(len(col), dtype="u1"), col, row), shape=(n, n))
    matrix = matrix.maximum(matrix.T).tocsr()
    matrix.setdiag(0)
    matrix.eliminate_zeros()
    matrix.sort_indices()
    if n != 75879 or matrix.nnz != 811480:
        raise ValueError("Incorrect EP-U projection")
    sha = hashlib.sha256(matrix.indptr.astype("<i4", copy=False))
    sha.update(matrix.indices.astype("<i4", copy=False))
    return matrix, dict(
        manifest,
        projection="simple undirected unweighted",
        arcs=matrix.nnz,
        projection_sha256=sha.hexdigest(),
    )


def reference(matrix):
    """Compute effective size, constraint and exact Wasserman–Faust scores."""
    import igraph as ig

    n = matrix.shape[0]
    u, v = matrix.nonzero()
    ids = u < v
    g = ig.Graph(n=n, edges=list(zip(u[ids].tolist(), v[ids].tolist())), directed=False)
    degree = np.array(g.degree(), dtype=float)
    cluster = np.asarray(g.transitivity_local_undirected(mode="zero"))
    size = degree - (degree - 1) * cluster
    size[degree == 0] = np.nan
    constraint = np.asarray(g.constraint())

    # Python's sort is stable in vertex order. Non-finite scores come last.
    def order(i):
        key = -size[i] if np.isfinite(size[i]) else np.inf
        tie = constraint[i] if np.isfinite(constraint[i]) else np.inf
        return key, tie

    candidates = sorted(range(n), key=order)[:32]
    distances = np.asarray(g.distances(source=candidates), dtype=float)
    reached = np.isfinite(distances)
    total = np.where(reached, distances, 0.0).sum(axis=1)
    score = np.divide(
        (reached.sum(axis=1) - 1.0) ** 2,
        (n - 1) * total,
        out=np.zeros(len(candidates)),
        where=total > 0,
    )
    ranked = sorted(zip(candidates, score.tolist()), key=lambda row: -row[1])
    source = ranked[0][0]
    selected = candidates.index(source)
    hops = np.where(reached[selected], distances[selected], -1).astype("i4")
    partition = g.connected_components()
    labels = np.array(partition.membership, dtype="i4")
    roots = np.full(len(partition), n, dtype="i4")
    np.minimum.at(roots, labels, np.arange(n, dtype="i4"))
    return {
        "effective_size": size,
        "constraint": constraint,
        "ranked": ranked,
        "source": source,
        "distances": hops,
        "components": roots[labels],
    }


def verify(observed, expected, count):
    for k in ("distances", "components", "effective_size", "constraint"):
        if np.shape(observed[k]) != expected[k].shape:
            raise ValueError(f"Incomplete {k} output")
    for k in ("distances", "components"):
        np.testing.assert_array_equal(observed[k], expected[k])
    for k in ("effective_size", "constraint"):
        np.testing.assert_allclose(
            observed[k], expected[k], rtol=1e-9, atol=1e-11, equal_nan=True
        )
    nodes, scores = zip(*observed["ranked"])
    ref_nodes, ref_scores = zip(*expected["ranked"])
    np.testing.assert_array_equal(nodes, ref_nodes)
    np.testing.assert_allclose(
        scores, ref_scores, rtol=1e-9, atol=1e-11, equal_nan=False
    )
    if observed["source"] != expected["source"]:
        raise ValueError("Different top candidate")
    steps = observed["profile"]
    if [s["operation"] for s in steps] != ["ego_metrics", "closeness", "bfs", "wcc"]:
        raise ValueError("Incomplete stage sequence")
    for step in steps:
        check_devices(step["backend"], step["devices"], count)


def certificate(answer, reference):
    """Record evidence from the returned result outside the timed interval."""
    result = {"source": int(answer["source"])}
    for key in ("distances", "components"):
        vector = np.ascontiguousarray(answer[key], dtype="<i4")
        result[key + "_sha256"] = hashlib.sha256(vector).hexdigest()
    for key in ("effective_size", "constraint"):
        values = np.asarray(answer[key], dtype=np.float64)
        target = np.asarray(reference[key], dtype=np.float64)
        valid = np.isfinite(target)
        difference = np.abs(values[valid] - target[valid])
        limit = 1e-11 + 1e-9 * np.abs(target[valid])
        result[key] = {
            "finite": int(valid.sum()),
            "max_abs_error": float(difference.max(initial=0)),
            "max_tolerance_fraction": float((difference / limit).max(initial=0)),
        }
    result["ranked"] = [[int(v), float(s)] for v, s in answer["ranked"]]
    return result


def measure(matrix, expected, count, rebuild, repeats):
    from easygraph.gpu._pipeline import _broker_stages

    def build():
        return eg.gpu.from_csr(matrix.indptr, matrix.indices, directed=False)

    samples = []
    start = time.perf_counter_ns()
    # Keep dispatch and cache policy identical. Only the input's lifetime
    # differs between the two arms. Disabling the cache can disable native CSR.
    with eg.gpu.use(count=count):
        graph = None if rebuild else build()
        setup = (time.perf_counter_ns() - start) * 1e-6
        labels = range(matrix.shape[0])
        for _ in range(2 + repeats):
            t = time.perf_counter_ns()
            if rebuild:
                answer = _broker_stages(build, labels, 32, "array", True)
            else:
                answer = eg.gpu.brokers(graph, k=32, output="array", profile=True)
            elapsed = (time.perf_counter_ns() - t) * 1e-6
            verify(answer, expected, count)
            samples.append(
                {
                    "ms": elapsed,
                    "steps": answer["profile"],
                    "result": certificate(answer, expected),
                }
            )
            del answer
    return {
        "mode": "rebuild" if rebuild else "shared",
        "count": count or "auto",
        "setup_ms": setup,
        "first_with_setup_ms": setup + samples[0]["ms"],
        "median_ms": statistics.median(x["ms"] for x in samples[2:]),
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--count", default="1", help="A positive GPU count, or auto")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Reconstruct CSR and device input at each stage",
    )
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--output", type=Path, help="A new .json file, otherwise write to stdout"
    )
    add_wait(parser)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("choose a new output file")
    if args.count != "auto" and (not args.count.isdecimal() or int(args.count) < 1):
        parser.error("--count must be positive or auto")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    matrix, manifest = projection(args.dataset)
    expected = reference(matrix)
    data = {
        "manifest": manifest,
        "reference": certificate(expected, expected),
        "distribution": DISTRIBUTION,
        "version": __version__,
        "source": expected["source"],
        "ranked": expected["ranked"],
        "reachable": int((expected["distances"] >= 0).sum()),
        "components": len(np.unique(expected["components"])),
    }
    if not args.reference_only:
        count = None if args.count == "auto" else int(args.count)
        info = ready(eg.gpu.info, count or 1, args.wait)
        data.update(measure(matrix, expected, count, args.rebuild, args.repeats))
        data["gpus"] = [{"id": d.id, "name": d.name} for d in info.devices]
        data["driver"] = info.driver
    text = json.dumps(data, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as out:
            print(text, file=out)
    else:
        print(text)


if __name__ == "__main__":
    main()
