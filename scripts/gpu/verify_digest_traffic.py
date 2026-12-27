"""Check first preparation, cache hits and traffic for device-assisted PageRank SHA-256."""

import argparse
import hashlib
import json
import os

from unittest.mock import patch

import numpy as np

import easygraph as eg


def check(ids, weighted, enabled):
    from easygraph.gpu._transfers import _digest_traffic

    # Each partition exceeds the 16 MiB input index threshold. Partial pages
    # remain on the host. A directed circulant has uniform stationary rank.
    per_device = 131073 if len(ids) == 1 else 262145
    n = per_device * len(ids)
    rows = np.arange(0, 32 * n + 1, 32, dtype="i4")
    u = np.arange(n, dtype="i4")[:, None]
    v = (u + np.arange(1, 33, dtype="i4")) % n
    v.sort(axis=1)
    weights = np.full(v.size, 2.5) if weighted else None
    graph = eg.gpu.from_csr(rows, v.ravel(), weights, directed=True)
    src = graph.prepare(graph_id="circle", devices=ids)
    method = "weighted_pr" if weighted else "pr"
    env = dict(
        EGMGPU_PAGERANK_HOST_TRANSPOSE="auto",
        EGMGPU_PAGERANK_TRANSPOSE_ENGINE="cusparse" if len(ids) == 1 else "auto",
        EGMGPU_PAGERANK_VIEW="transpose",
        EGGPU_PAGERANK_DEVICE_DIGEST=str(enabled),
        EGGPU_PAGERANK_BLOCK_DIGEST="1",
        EGGPU_PAGERANK_INDEX_DIGEST="1",
    )
    with patch.dict(os.environ, env), eg.gpu.Session.native(
        {"g": src}, devices=ids
    ) as session:
        first = session.query("g", method, {"tolerance_l1": 1.0e-9})
        next_result = session.query("g", method, {"tolerance_l1": 1.0e-9})
        assert first.values.shape == next_result.values.shape == (n,)
        assert not np.shares_memory(first.values, next_result.values)
        np.testing.assert_array_equal(first.values, next_result.values)
        err = float(np.abs(first.values - 1 / n).sum())
        assert err <= 1.0e-10, err
        meta = first.backend_metrics
        assert meta["host_transpose_engine"] == "cusparse"
        cached = next_result.backend_metrics
        assert not meta["host_view_cache_hit"] and cached["host_view_cache_hit"]
        counts = _digest_traffic(meta)
        reused = _digest_traffic(cached)
        for name in ["digest_h2d_bytes", "digest_d2h_bytes", "digest_reused_bytes"]:
            amount = meta[name + "_first_prepare"]
            assert cached[name + "_first_prepare"] == amount
            assert (counts[name], reused[name]) == (amount, 0), name
        expected = (
            enabled * (per_device - 1) * 32 * 4 * len(ids) * (3 if weighted else 1)
        )
        assert 128 * counts["digest_d2h_bytes"] == expected, (counts, expected)
        assert counts["digest_h2d_bytes"] == (expected if len(ids) > 1 else 0)
        assert counts["digest_reused_bytes"] == (expected if len(ids) == 1 else 0)
        asynchronous = False
        if len(ids) == 1:
            assert meta["digest_peak_device_bytes_bound_first_prepare"] == 0
            build = meta["cusparse_transpose_original_build"]
            asynchronous = build["host_prepare_async"]
            assert type(asynchronous) is bool
            if any(
                os.environ.get(key) == "1"
                for key in ("EGGPU_HOST_PLAN_THREADS", "OMP_NUM_THREADS")
            ):
                assert not asynchronous
            timing = meta["host_cusparse_transpose_original_build_seconds"]
            for name in ("host_csc_allocation", "host_csc_exposed"):
                assert 0 <= timing[name] <= timing["total"]
            if not asynchronous:
                assert timing["host_csc_allocation"] == timing["host_csc_exposed"]
            assert (
                next_result.backend_metrics["cusparse_transpose_original_build"]
                == build
            )
        return dict(
            devices=ids,
            n=n,
            method=method,
            host_prepare_async=asynchronous,
            enabled=enabled,
            error=err,
            sha=hashlib.sha256(first.values).hexdigest(),
            **counts,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices", nargs="+", type=int, required=True)
    ids = tuple(p.parse_args().devices)
    if not __debug__ or min(ids) < 0 or len(set(ids)) != len(ids):
        p.error("Enable Python assertions and select distinct devices")
    for weighted in (False, True):
        host = check(ids, weighted, 0)
        print(json.dumps(host, allow_nan=False), flush=True)
        accelerated = check(ids, weighted, 1)
        assert host["sha"] == accelerated["sha"]
        print(json.dumps(accelerated, allow_nan=False), flush=True)
