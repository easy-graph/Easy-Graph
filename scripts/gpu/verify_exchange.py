"""Check PageRank exchanges against independent host solutions.

Use a CUDA build with already allocated GPUs. This script only reads the
environment. Set EGGPU_COMM_BACKEND=host_staging to test the PCIe path on
a machine that also exposes peer access. Pass --expect-packed to require the
two-rank sparse exchange, including zero senders and graphs with no halo.
Add --large for weighted pairs on both sides of the chunk threshold.
"""

if not __debug__:
    raise RuntimeError("Verification requires assertions (no -O or PYTHONOPTIMIZE)")

import argparse
import json

import numpy as np

import easygraph as eg


def inputs():
    rng = np.random.default_rng(2017)
    n = 32
    # Random cross-partition edges, a loop, two dangling destinations and
    # both asymmetric cases. The number of sends can be zero on either rank.
    for name in ("mixed", "independent", "left", "right"):
        matrix = rng.integers(0, 7, size=(n, n), dtype=np.int32)
        matrix[rng.random(matrix.shape) < 0.86] = 0
        if name in ("independent", "left"):
            matrix[16:, :16] = 0
        if name in ("independent", "right"):
            matrix[:16, 16:] = 0
        if name in ("mixed", "left"):
            matrix[3, 22] = 4
        if name in ("mixed", "right"):
            matrix[23, 7] = 5
        matrix[3, 3] = 1
        matrix[[2, 18]] = 0
        yield name, matrix


def solve(matrix):
    n = len(matrix)
    strength = matrix.sum(axis=1, keepdims=True)
    transition = np.divide(
        matrix, strength, where=strength != 0, out=np.full(matrix.shape, 1.0 / n)
    )
    return np.linalg.solve(np.eye(n) - 0.85 * transition.T, np.full(n, 0.15 / n))


def check_packed(rec, devices, sends, attempt):
    # Ranks follow the input partitions even if worker device IDs are reversed.
    size = sum(sends)
    assert tuple(rec["devices_used"]) == tuple(devices)
    reported = rec["halo_values_per_iteration"]
    assert reported == size, (sends, reported)
    assert rec["host_sparse_active"] == bool(size)
    assert rec["iterations"] > 0
    assert rec["host_staging_bytes"] == 16 * size * rec["iterations"]
    # An inactive exchange need not publish any per-rank counters.
    for key, expected in (
        ("host_sparse_send_values_by_rank", sends),
        ("host_sparse_receive_values_by_rank", sends[::-1]),
    ):
        if size or key in rec:
            assert tuple(rec[key]) == expected, (key, rec[key], expected)
    if size:
        assert rec["host_sparse_plan_cache_hit"] == (attempt > 0)


def run(devices, expect_packed):
    checks = []
    for name, matrix in inputs():
        # Multiple arcs from one source to the other rank need just one value.
        half = len(matrix) // 2
        sends = (
            np.count_nonzero(matrix[:half, half:].any(axis=1)),
            np.count_nonzero(matrix[half:, :half].any(axis=1)),
        )
        u, v = np.nonzero(matrix)
        weighted = eg.gpu.from_csr(
            np.cumsum(np.r_[0, np.bincount(u, minlength=len(matrix))], dtype=np.int32),
            v.astype(np.int32),
            matrix[u, v].astype(np.float64),
        ).prepare(devices=devices, graph_id=name)
        plain = weighted.topology(graph_id=name + "_plain")
        with eg.gpu.Session.native(
            {"G": weighted, "U": plain}, devices=devices, output_mode="owned"
        ) as session:
            for key, op, data in (
                ("G", "weighted_pr", matrix),
                ("U", "pr", matrix > 0),
            ):
                reference = solve(data)
                for attempt in range(3):
                    answer = session.query(key, op, {"tolerance_l1": 1e-12})
                    assert answer.values.shape == reference.shape
                    np.testing.assert_allclose(
                        answer.values, reference, atol=1e-11, rtol=0
                    )
                    rec = answer.backend_metrics
                    size = rec["halo_values_per_iteration"]
                    if expect_packed or (
                        len(devices) == 2
                        and rec.get("requested_halo_exchange") == "host_sparse"
                    ):
                        check_packed(rec, devices, sends, attempt)
                    elif len(devices) == 2:
                        assert size == sum(sends), (name, sends, size)
                checks.append(
                    {
                        "graph": name,
                        "algorithm": op,
                        "repetitions": 3,
                        "exchange": rec["halo_exchange"],
                        "halo": size,
                        "bytes": rec["host_staging_bytes"],
                        "max_error": float(np.max(np.abs(answer.values - reference))),
                    }
                )
    return checks


def check_large(devices, expect_packed):
    """Compare opposite directions just below and above the chunk threshold."""
    checks = []
    for half in ((1 << 19) - 1, (1 << 19) + 13):
        # Each pair has two self-loops and two cross-partition arcs.
        # Solve the 2x2 stationary systems directly, with distinct strengths.
        n = 2 * half
        left = np.arange(half, dtype=np.int32)
        pairs = np.column_stack((left, left + half))
        cols = np.tile(pairs, (2, 1)).ravel()
        weights = np.ones((n, 2), dtype=np.float64)
        weights[:half, 0] += left % 13
        weights[half:, 1] += left % 7
        p = 1 / (1 + weights[:half, 0])
        q = 1 / (1 + weights[half:, 1])
        first = (0.15 + 1.7 * q) / (n * (0.15 + 0.85 * (p + q)))
        expected = np.concatenate((first, 2.0 / n - first))
        graph = eg.gpu.from_csr(
            np.arange(0, 2 * n + 1, 2, dtype=np.int32), cols, weights.ravel()
        ).prepare(devices=devices, graph_id="pairs")
        with eg.gpu.Session.native(
            {"G": graph}, devices=devices, output_mode="owned"
        ) as session:
            for attempt in range(3):
                result = session.query("G", "weighted_pr", {"tolerance_l1": 1e-11})
                assert result.values.shape == expected.shape
                error = float(np.abs(result.values - expected).sum())
                assert error < 1e-9, error
                rec = result.backend_metrics
                if expect_packed or rec.get("requested_halo_exchange") == "host_sparse":
                    check_packed(rec, devices, (half, half), attempt)
                    assert rec["host_sparse_chunks"] == (8 if half >= 1 << 19 else 1)
                else:
                    assert rec["halo_values_per_iteration"] == n
            checks.append(
                {
                    "graph": "pairs",
                    "vertices": n,
                    "algorithm": "weighted_pr",
                    "repetitions": 3,
                    "exchange": rec["halo_exchange"],
                    "chunks": rec["host_sparse_chunks"],
                    "l1_error": error,
                }
            )
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", type=int, default=[0, 1])
    parser.add_argument("--expect-packed", action="store_true")
    parser.add_argument("--large", action="store_true")
    args = parser.parse_args()
    if args.expect_packed and len(args.devices) != 2:
        parser.error("--expect-packed needs two devices")
    if args.large and len(args.devices) != 2:
        parser.error("--large needs two devices")
    checks = run(tuple(args.devices), args.expect_packed)
    if args.large:
        checks.extend(check_large(tuple(args.devices), args.expect_packed))
    print(json.dumps(checks, allow_nan=False))
