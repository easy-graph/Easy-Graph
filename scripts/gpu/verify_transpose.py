"""Compare native PageRank transpose policies and exercise the scratch limit.

Run on one allocated CUDA device, or add --peer for a pair of devices.
Use --weighted for FP64 input values. The synthetic CSR has a hub,
a dangling vertex and enough arcs to exercise the automatic size rule.
No device-sized artificial memory pressure is needed to test fallback.
"""

import argparse
import json
import os

from unittest.mock import patch

import numpy as np

from scipy.sparse import csr_matrix

import easygraph as eg


def fixture():
    n = (1 << 19) + 3
    degree = 32
    offsets = (np.arange(n + 1, dtype=np.int32) * degree).clip(max=(n - 1) * degree)
    columns = np.empty((n - 1, degree), dtype=np.int32)
    x = np.arange(n - 1, dtype=np.int32)
    columns[:, 0] = 0
    for j in range(1, degree):
        columns[:, j] = (x * 127 + 163 * j) % (n - 1) + 1
    columns.sort(axis=1)
    return offsets, columns.ravel()


def residual(offsets, columns, values, weights=None):
    n = len(offsets) - 1
    data = np.ones(len(columns), dtype=np.uint8) if weights is None else weights
    csr = csr_matrix((data, columns, offsets), shape=(n, n))
    degree = np.asarray(csr.sum(axis=1), dtype=np.float64).ravel()
    dangling = values[degree == 0].sum()
    pull = csr.T @ np.divide(
        values, degree, out=np.zeros_like(values), where=degree != 0
    )
    expected = 0.85 * pull + (0.15 + 0.85 * dangling) / n
    return float(np.abs(expected - values).sum())


def run(device, check_inputs, peer=None, static=False, weighted=False):
    devices = (device,) if peer is None else (device, peer)
    if len(set(devices)) != len(devices) or min(devices) < 0:
        raise ValueError("Use distinct nonnegative logical devices")
    row, col = fixture()
    n = len(row) - 1
    weights = None
    if weighted:
        pattern = np.array([0.0, 0.03125, 1.125, 2.625, 5.5])
        weights = np.tile(pattern, (len(col) + 4) // 5)[: len(col)]
        weights[: row[1]] = 0.0
    method = "weighted_pr" if weighted else "pr"
    inputs = eg.gpu.from_csr(row, col, weights=weights)
    if check_inputs:
        value = np.full(n, 1.0 / n)
        distance = residual(row, col, value, weights)
        if not (distance > 1.0e-4 and len(inputs) == n):
            raise AssertionError("Expected a nontrivial stationary distribution")
        return {"n": n, "m": len(col), "uniform_residual": distance}

    graph = inputs.prepare(
        graph_id="sample",
        devices=devices,
        projection="stored" if weighted else "topology",
    )
    # Test the post-bufferSize refusal separately from the initial reserve.
    payload = (len(row) + len(col)) * 4 + (weights.nbytes if weighted else 0)
    arrays = payload * 2
    settings = (
        ("cpu", 0, "cpu", "explicit_engine"),
        ("auto", 1, "cpu", "array_limit"),
        ("auto", arrays, "cusparse", "window_unweighted_csr"),
        ("auto", 0, "cpu", "disabled_by_limit"),
        ("auto", 1 << 30, "cusparse", "large_unweighted_csr"),
        ("cusparse", 0, "cusparse", "explicit_engine"),
    )
    if peer is not None:
        settings = (
            ("cpu", 0, "cpu", "explicit_engine"),
            ("auto", 1, "cpu", "array_limit"),
            ("auto", 0, "cpu", "disabled_by_limit"),
            ("auto", 1 << 30, "cpu", "host_pair_control"),
            ("auto", 1 << 30, "cpu", "host_pair_control"),
            ("auto", 1 << 30, "cusparse", "range_unweighted_csr"),
        )
    if weighted:
        settings = tuple(
            (a, b, c, d.replace("unweighted", "weighted")) for a, b, c, d in settings
        )
    reference = None
    results = []
    env = {
        "EGMGPU_PAGERANK_VIEW": "transpose",
        "EGMGPU_PAGERANK_HOST_TRANSPOSE": "auto",
    }
    factory = eg.gpu.Session.native_static if static else eg.gpu.Session.native
    # A static SSSP certificate for byte weights cannot admit the
    # fractional input used here for weighted PageRank.
    options = {"sssp_encoding": "f64"} if static and weighted else {}
    with factory({"g": graph}, devices=devices, **options) as session:
        choices = iter(("0", "1"))
        for engine, bound, selected, why in settings:
            env["EGMGPU_PAGERANK_TRANSPOSE_ENGINE"] = engine
            env["EGGPU_PAGERANK_AUTO_TRANSPOSE_LIMIT_BYTES"] = str(bound)
            with patch.dict(os.environ, env):
                if why == "host_pair_control":
                    pair = next(choices)
                    os.environ["EGGPU_PAGERANK_PAIR_TRANSPOSE"] = pair
                else:
                    os.environ.pop("EGGPU_PAGERANK_PAIR_TRANSPOSE", None)
                args = {"tolerance_l1": 1e-10}
                first = session.query("g", method, args)
                again = session.query("g", method, args)
            record = first.backend_metrics
            if (
                record["host_transpose_requested"] != engine
                or record["host_transpose_engine"] != selected
                or record["host_transpose_reason"] != why
                or record["host_view_cache_hit"]
                or not again.backend_metrics["host_view_cache_hit"]
                or again.backend_metrics["host_transpose_reason"] != why
            ):
                raise AssertionError(
                    (
                        engine,
                        why,
                        record.get("host_transpose_reason"),
                        record.get("host_view_cache_hit"),
                    )
                )
            if why == "host_pair_control":
                cpu = record["packed_transpose_original_build"]
                if bool(cpu["two_rank_cursors"]) != (pair == "1"):
                    raise AssertionError((pair, cpu))
            if why.startswith("window_") and (
                record["host_transpose_whole_declined"] != "workspace_limit"
                or record["range_transpose_original_build"]["source_windows"] < 2
            ):
                raise AssertionError(record["host_transpose_method"])
            if selected == "cusparse" and (
                peer is not None or why.startswith("window_")
            ):
                plan = record["range_transpose_original_build"]
                if (
                    not plan["conversion_performed"]
                    or plan["workers"] not in (1, 2)
                    or plan["source_windows"] < len(devices)
                    or not 0
                    < plan["largest_device_peak_bytes"]
                    <= plan["aggregate_peak_upper_bound_bytes"]
                    <= bound
                    or plan["largest_device_peak_bytes"] > bound // len(devices)
                    or plan["temporary_bytes_are_current_resident"]
                    or min(plan["h2d_bytes"], plan["d2h_bytes"]) < payload
                    or again.backend_metrics["range_transpose_original_build"] != plan
                ):
                    raise AssertionError(plan)
            elif selected == "cusparse":
                original = record["cusparse_transpose_original_build"]
                if (
                    original["logical_device"] != device
                    or not original["conversion_performed"]
                    or original["temporary_bytes_are_current_resident"]
                    or original["h2d_bytes"] != payload
                    or original["d2h_bytes"] != payload
                    or original["temporary_explicit_device_peak_bytes"]
                    != arrays + original["workspace_bytes"]
                ):
                    raise AssertionError(original)
            if reference is None:
                reference = first.values
            err = residual(row, col, first.values, weights)
            if not 0 <= err < 1e-9:
                raise AssertionError(err)
            for answer in (first, again):
                if not answer.values.flags.owndata or answer.values.flags.writeable:
                    raise AssertionError("Invalid result ownership")
                np.testing.assert_allclose(answer.values, reference, atol=1e-12, rtol=0)
            results.append(
                {"selected": selected, "reason": why, "limit": bound, "residual": err}
            )
    return {
        "n": n,
        "m": len(col),
        "device": device,
        "peer": peer,
        "static": static,
        "checks": results,
        **({"weighted": True} if weighted else {}),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--peer", type=int, help="Additional allocated logical device")
    parser.add_argument(
        "--static", action="store_true", help="Use Session.native_static"
    )
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--weighted", action="store_true")
    args = parser.parse_args()
    check = run(args.device, args.check_inputs, args.peer, args.static, args.weighted)
    print(json.dumps(check, allow_nan=False))
