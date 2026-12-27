"""Time synchronous EGGPU requests and verify the complete host output.

Run from an installed checkout. Input is either a square SciPy CSR .npz, a
published EGGPU directory, a canonical binary CSR, or a small example. Preparation, reference
construction and verification are outside the measured interval. No operator
result is reused. The CPU check needs extra memory proportional to graph size.
"""

import argparse
import json
import os
import statistics
import time

from dataclasses import asdict
from pathlib import Path

import numpy as np

from benchmark_idle import add_wait
from benchmark_idle import check_devices
from benchmark_idle import ready
from reference_answers import component_labels
from scipy import sparse
from scipy.sparse import csgraph

import easygraph as eg

from easygraph._version import DISTRIBUTION
from easygraph._version import __version__


def inputs(args):
    if args.matrix:
        matrix = sparse.load_npz(args.matrix)
        if matrix.format != "csr" or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("Supply a square CSR matrix")
        offsets, indices, costs = matrix.indptr, matrix.indices, matrix.data
        if costs.dtype.kind == "b":
            costs = costs.astype(np.uint8)
    elif args.prefix:
        # A prefix identifies <prefix>.ptr and <prefix>.idx. Both are native
        # int32 arrays. Optional .weights stores one native int32 cost per arc.
        offsets = np.memmap(args.prefix + ".ptr", mode="r", dtype=np.int32)
        indices = np.memmap(args.prefix + ".idx", mode="r", dtype=np.int32)
        weights = Path(args.prefix + ".weights")
        costs = None
        if weights.exists():
            costs = np.memmap(weights, mode="r", dtype=np.int32)
            if costs.size and costs.min() >= 0 and costs.max() <= 255:
                costs = costs.astype(np.uint8)
    else:
        rng = np.random.default_rng(args.seed)
        n = args.nodes
        src = np.repeat(np.arange(n, dtype=np.int32), 8)
        dest = rng.integers(0, n, len(src), dtype=np.int32)
        dest[::8] = (src[::8] + 1) % n
        matrix = sparse.csr_matrix(
            (np.ones(len(src), dtype=np.uint8), (src, dest)), shape=(n, n)
        )
        offsets, indices, costs = matrix.indptr, matrix.indices, None
    if costs is None:
        costs = np.random.default_rng(args.seed).integers(
            1, 17, size=len(indices), dtype=np.uint8
        )
    return offsets, indices, costs


def requests(op, n):
    if op == "w1":
        return "w1"
    if op == "pr":
        return [("pr", {"alpha": 0.85, "tol": 1.0e-6 / n, "max_iter": 200})]
    return [op]


def reference(matrix, source, op):
    if op == "wcc":
        return component_labels(matrix)[1]
    if op == "bfs":
        distances = csgraph.dijkstra(
            matrix, indices=source, directed=True, unweighted=True
        )
        return np.where(np.isfinite(distances), distances, -1).astype(np.int32)
    if op == "sssp":
        return csgraph.dijkstra(matrix, indices=[source], directed=True)
    adjacency = sparse.csr_matrix(
        (np.ones(matrix.nnz, dtype=np.uint8), matrix.indices, matrix.indptr),
        shape=matrix.shape,
        copy=False,
    )
    degree = np.diff(adjacency.indptr)
    dangling = degree == 0
    degree[dangling] = 1
    return adjacency.T, degree, dangling


def verify(op, values, expected):
    if op != "pr":
        if np.shape(values) != expected.shape:
            raise ValueError(f"Incomplete {op} output")
        if op == "sssp":
            np.testing.assert_allclose(
                values, expected, rtol=1.0e-12, atol=0, equal_nan=False
            )
        else:
            np.testing.assert_array_equal(values, expected)
        return None
    transpose, degree, dangling = expected
    x = np.asarray(values, dtype=np.float64)
    if (
        x.shape != degree.shape
        or not np.isfinite(x).all()
        or (x < 0).any()
        or abs(x.sum() - 1) > 1.0e-8
    ):
        raise ValueError("Invalid PageRank distribution")
    y = 0.85 * (transpose @ (x / degree)) + (0.15 + 0.85 * x[dangling].sum()) / x.size
    residual = float(np.abs(y - x).sum())
    if residual > 1.0e-6:
        raise ValueError(f"PageRank L1 residual is {residual}")
    return residual


def measure(graph, expected, args, op, width, answers=None):
    jobs = requests(op, len(graph))
    durations, placements, backends = [], [], []
    comparisons = []
    count = None if width in {"auto", "cpu"} else int(width)
    capacity = None if args.cache_mib is None else args.cache_mib << 20
    with eg.gpu.use(count=count, cache_bytes=capacity):
        for rep in range(args.warmup + args.repeat):
            started = time.perf_counter_ns()
            result = graph.run(jobs, source=args.source)
            durations.append((time.perf_counter_ns() - started) * 1.0e-6)
            placements.append([step.devices for step in result.steps])
            backends.append([step.backend for step in result.steps])
            if [step.operation for step in result.steps] != list(expected) * (
                2 if op == "w1" else 1
            ):
                raise RuntimeError("Unexpected workflow step sequence")
            for backend, devices in zip(backends[-1], placements[-1]):
                if width == "cpu":
                    if backend != "default" or devices:
                        raise RuntimeError("Expected CPU execution")
                else:
                    check_devices(backend, devices, count)
            if rep == 0 or rep + 1 == args.warmup + args.repeat:
                residuals = []
                for step in result.steps:
                    residual = None
                    if answers is None or step.operation == "pr":
                        residual = verify(
                            step.operation, step.value, expected[step.operation]
                        )
                    if answers is not None:
                        proof = answers.compare(step.operation, step.value, residual)
                        comparisons.append({"repetition": rep, **proof})
                    if residual is not None:
                        residuals.append(residual)
                del step
                if rep == 0:
                    first_residuals = residuals
            if rep + 1 < args.warmup + args.repeat:
                del result
        return {
            "operation": op,
            "width": width,
            "source": args.source,
            "devices": placements,
            "backend": backends,
            "median_ms": statistics.median(durations[args.warmup :]),
            "cold_ms": durations[0],
            "times_ms": durations,
            "warmup": args.warmup,
            "cold_verified": True,
            "cold_pr_residuals": first_residuals,
            "final_verified": True,
            "pr_residuals": residuals,
            "cpu_comparisons": comparisons,
            "cache": result.cache,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--matrix", type=Path)
    source.add_argument(
        "--dataset",
        type=Path,
        help="Extracted ICDE graph directory with the three published CSR .bin arrays",
    )
    source.add_argument("--prefix", help="Binary CSR file prefix")
    source.add_argument("--nodes", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=4213)
    parser.add_argument("--source", type=int, default=0)
    parser.add_argument(
        "--counts",
        nargs="+",
        default=["auto"],
        help="auto, positive GPU counts, or cpu alone",
    )
    parser.add_argument(
        "--ops",
        nargs="+",
        choices=("bfs", "sssp", "wcc", "pr", "w1"),
        default=["bfs", "sssp", "wcc", "pr"],
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--cache-mib", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--answers",
        type=Path,
        help="Use results from reference_answers.py with the same dataset and source",
    )
    parser.add_argument(
        "--rank-vector", type=Path, help="Also compare the complete CPU PageRank vector"
    )
    add_wait(parser)
    args = parser.parse_args()
    if min(args.repeat, args.warmup, args.nodes) < 1:
        parser.error("Provide positive repeat, warmup and node counts")
    if args.answers and args.dataset is None:
        parser.error("--answers requires --dataset")
    if args.rank_vector and args.answers is None:
        parser.error("--rank-vector requires --answers")
    if args.output is not None and args.output.exists():
        parser.error("Choose a new output path")
    cpu = args.counts == ["cpu"]
    if cpu:
        if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("", "-1"):
            parser.error("Run CPU validation with CUDA_VISIBLE_DEVICES=''")
    elif any(w != "auto" and (not w.isdecimal() or int(w) < 1) for w in args.counts):
        parser.error("Supply GPU counts or cpu alone")
    if cpu:
        inventory = eg.gpu.info()
    else:
        width = max(1 if mode == "auto" else int(mode) for mode in args.counts)
        inventory = ready(eg.gpu.info, width, args.wait)
    dataset = None
    if args.dataset is not None:
        from icde_inputs import read_dataset

        (row, col, cost), dataset = read_dataset(args.dataset)
    else:
        row, col, cost = inputs(args)
    answers = None
    if args.answers:
        from icde_checks import ReferenceAnswers

        ref = json.loads(args.answers.read_text(encoding="utf-8"))
        rank = (
            np.load(args.rank_vector, mmap_mode="r", allow_pickle=False)
            if args.rank_vector
            else None
        )
        answers = ReferenceAnswers(ref, dataset, args.source, rank)
    t0 = time.perf_counter()
    graph = eg.gpu.from_csr(
        row, col, cost, directed=dataset is None or dataset["directed"]
    )
    admission_ms = (time.perf_counter() - t0) * 1000
    if args.source not in graph:
        parser.error("Source index outside the graph")
    matrix = sparse.csr_matrix((cost, col, row), shape=(len(graph), len(graph)))
    payload = {
        "distribution": DISTRIBUTION,
        "version": __version__,
        "driver": inventory.driver,
        "models": [d.name for d in inventory.devices],
        "links": [asdict(link) for link in inventory.links],
        "seed": args.seed if dataset is None else None,
        "dataset": dataset,
        "graph": asdict(eg.gpu.graph_profile(graph)),
        "admission_ms": admission_ms,
        "requests": [],
    }
    for op in args.ops:
        expected = {
            name: (
                reference(matrix, args.source, name)
                if answers is None or name == "pr"
                else None
            )
            for name in (("pr", "wcc", "bfs", "sssp") if op == "w1" else (op,))
        }
        for width in args.counts:
            row = measure(graph, expected, args, op, width, answers)
            payload["requests"].append(row)
            print(
                f"{op:5}  {width:>4}  {row['median_ms']:.3f} ms  verified "
                f" {row['devices'][-1]}"
            )
        del expected
    if args.output:
        with args.output.open("x", encoding="utf-8") as stream:
            print(json.dumps(payload, indent=2, allow_nan=False), file=stream)


if __name__ == "__main__":
    main()
