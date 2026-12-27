"""Check threshold and row sharing after the first native commit of a CSR input."""

import argparse
import hashlib
import json
import os

from unittest.mock import patch

import numpy as np

from scipy.sparse import csr_matrix

import easygraph as eg


def check(ids, size, setting):
    n = size * len(ids)
    row = np.arange(0, 3 * n + 1, 3, dtype="i4")
    u = np.arange(n, dtype="i4")[:, None]
    col = np.sort((u + np.array([1, 2, n // 2], dtype="i4")) % n, axis=1).ravel()
    cost = np.full(len(col), 2.0)
    base = eg.gpu.from_csr(row, col, cost.copy(), directed=True).prepare(
        graph_id="base", devices=ids
    )
    versions = [("base", None), ("start", 0.0), ("quarter", 0.125), ("equal", 2.0)]
    receipts = []
    with eg.gpu.Session.native(
        {"base": base}, devices=ids, route="lease_sparse", commit_digest="overlay"
    ) as session:
        before = None
        for name, weight in versions:
            if before is not None:
                locations = np.arange(0, n, size)
                values = [(int(i), int(col[3 * i]), weight) for i in locations]
                session.commit_weights(
                    before, name, base.updates(values), storage="native_memory"
                )
                cost[3 * locations] = weight
            result = session.query(name, "weighted_pr", {"tolerance_l1": 1.0e-11})
            info = result.backend_metrics
            x = result.values
            m = csr_matrix((cost, col, row), shape=(n, n))
            d = m.sum(axis=1).A1
            residual = np.abs(x - 0.85 * (m.T @ (x / d)) - 0.15 / n).sum()
            assert (
                residual <= 1.001e-11 and abs(x.sum() - 1) < 1e-10 and x.min() >= 0
            ), residual
            expected = (
                setting == "1"
                or setting == "auto"
                and size >= 2**17
                and name != "base"
            )
            tracked = info["host_rank_sum_column_bytes"]
            assert tracked == 8 * n * int(expected), (name, setting, size, tracked)
            assert info["host_rank_sum_changes_first_prepare"] == (
                len(ids) if name != "base" and expected else 0
            )
            stats = info["native_dynamic_patch"]["per_device_delta"].values()

            def movement(key):
                return sum(x.get("rank_sum_" + key, 0) for x in stats)

            uploaded = movement("patch_h2d_bytes")
            full = movement("weight_full_h2d_bytes")
            if not expected:
                assert uploaded == full == 0
            if expected and name == "quarter":
                assert uploaded == 12 * len(ids) and full == 0, (uploaded, full)
            receipts.append(
                dict(
                    version=name,
                    sha=hashlib.sha256(x).hexdigest(),
                    residual=float(residual),
                    tracked=tracked,
                    patch=uploaded,
                    full=full,
                )
            )
            if before is not None:
                session.drop_snapshot(before)
            before = name
    return dict(devices=ids, per_device=size, setting=setting, versions=receipts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices", type=int, nargs="+", required=True)
    ids = tuple(p.parse_args().devices)
    if not __debug__ or min(ids) < 0 or len(set(ids)) != len(ids):
        p.error("Use Python assertions and distinct nonnegative IDs")
    env = "EGGPU_PAGERANK_ROW_SUMS"
    for size in (2**17 - 1, 2**17, 2**17 + 1):
        reference = None
        for setting in ("auto", "0", "1"):
            with patch.dict(
                os.environ,
                {"EGGPU_PAGERANK_WEIGHT_PATCH": "1", "EGGPU_PAGERANK_SPARSE_HOST": "1"},
            ):
                if setting == "auto":
                    os.environ.pop(env, None)
                else:
                    os.environ[env] = setting
                result = check(ids, size, setting)
                digests = [v["sha"] for v in result["versions"]]
                if reference is None:
                    reference = digests
                assert digests == reference
                print(json.dumps(result, allow_nan=False), flush=True)
