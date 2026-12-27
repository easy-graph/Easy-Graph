"""Check native PageRank repeatability and its equation for each pull schedule.

Call with --devices 0, --devices 0 1 or the reverse logical order. A fixed
layout should reproduce the exact output, stopping residual and iteration.
Different summation orders only need to agree within numerical tolerance.
"""
import argparse
import hashlib
import json
import os

from unittest.mock import patch

import numpy as np

from scipy.sparse import csr_matrix

import easygraph as eg


def fixture(n, mode):
    # One very heavy destination, a mix of short rows, and cross-partition arcs.
    # Use different strides. Avoid relying on any particular vertex split.
    x = np.arange(n, dtype=np.int64)
    rows = np.tile(x, 7)
    cols = np.concatenate(
        [0 * x, (x + 1) % n, n - 1 - x] + [(x * 127 + j * 163) % n for j in range(4)]
    )
    pairs = np.unique(rows * n + cols)
    if mode == "dangling":
        pairs = pairs[(pairs // n) % 5 != 2]
    rows = pairs // n
    col = (pairs % n).astype("i4")
    ptr = np.cumsum(np.r_[0, np.bincount(rows, minlength=n)], dtype="i4")
    weight = None
    if mode in ("zero_weight", "positive"):
        weight = (1 + pairs % 29) / 16.0
        if mode == "zero_weight":
            weight[(rows % 7) == 5] = 0.0
    G = eg.gpu.from_csr(ptr, col, weights=weight, directed=True)
    values = weight if weight is not None else np.ones(len(col))
    matrix = csr_matrix((values, col, ptr), shape=(n, n))
    total = np.asarray(matrix.sum(axis=1)).ravel()

    def equation(rank):
        mass = rank[total == 0].sum()
        pull = matrix.T @ np.divide(
            rank, total, out=np.zeros_like(rank), where=total != 0
        )
        return np.linalg.norm(rank - 0.85 * pull - ((1.0 - 0.85) + 0.85 * mass) / n, 1)

    return (
        G,
        "weighted_pr" if weight is not None else "pr",
        bool((total == 0).any()),
        equation,
    )


def verify(n, mode, ids):
    g, method, dangling, equation = fixture(n, mode)
    view = "stored" if method == "weighted_pr" else "topology"
    graph = g.prepare(graph_id="sample", devices=ids, projection=view)
    reference = None
    with eg.gpu.Session.native(
        {"g": graph}, devices=ids, output_mode="owned"
    ) as session:
        for pull in ("split", "vector8", "vector16", "vector32"):
            for schedule in ("streamed", "legacy"):
                with patch.dict(
                    os.environ,
                    {
                        "EGMGPU_PAGERANK_PULL": pull,
                        "EGMGPU_PAGERANK_SCHEDULE": schedule,
                    },
                ):
                    stamps = []
                    errors = []
                    for _ in range(3):
                        response = session.query(
                            "g", method, {"tolerance_l1": 1e-10, "max_iter": 350}
                        )
                        rank = response.values
                        info = response.backend_metrics
                        assert (
                            info["execution_schedule"] == schedule
                            and info["pull_row_policy"] == pull
                        )
                        assert info["ordered_local_sums"] and info["converged"]
                        assert bool(info["has_dangling_vertices"]) == dangling, (
                            info["has_dangling_vertices"],
                            dangling,
                        )
                        assert rank.shape == (n,) and rank.dtype == np.float64
                        assert not rank.flags.writeable and rank.flags.owndata
                        assert rank.min() >= 0.0 and abs(rank.sum() - 1.0) < 1e-11
                        check = float(equation(rank))
                        assert (
                            check <= 1.0001e-10
                            and 0.0 <= info["residual"] <= 1.0001e-10
                        )
                        if reference is None:
                            reference = rank.copy()
                        diff = float(np.linalg.norm(rank - reference, 1))
                        assert diff < 1e-11, diff
                        stamps.append(
                            (
                                hashlib.sha256(rank).hexdigest(),
                                int(info["iterations"]),
                                float(info["residual"]).hex(),
                            )
                        )
                        errors.append(check)
                    assert len(set(stamps)) == 1, (ids, mode, n, schedule, pull, stamps)
                    yield dict(
                        devices=ids,
                        n=n,
                        mode=mode,
                        pull=pull,
                        schedule=schedule,
                        method=method,
                        dangling=dangling,
                        stamps=stamps,
                        l1=diff,
                        checks=errors,
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=int, nargs="+", required=True)
    args = parser.parse_args()
    ids = tuple(args.devices)
    if min(ids) < 0 or len(set(ids)) != len(ids):
        parser.error("Select distinct nonnegative logical devices")
    if not __debug__:
        parser.error("Verification requires Python assertions")
    env = {
        "EGMGPU_PAGERANK_VIEW": "transpose",
        "EGMGPU_PAGERANK_HOST_TRANSPOSE": "auto",
        "EGMGPU_PAGERANK_TRANSPOSE_ENGINE": "cpu",
    }
    with patch.dict(os.environ, env):
        for n, mode in (
            (259, "complete"),
            (516, "zero_weight"),
            (1027, "dangling"),
            (32768 * len(ids) + 3, "positive"),
            (32768 * len(ids) + 3, "zero_weight"),
        ):
            for row in verify(n, mode, ids):
                print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
