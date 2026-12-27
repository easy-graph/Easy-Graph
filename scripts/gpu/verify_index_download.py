"""Check cuSPARSE transpose, temporary storage and PageRank results.

Use a fresh process on an allocated GPU. --check-inputs is CPU-only.
"""
import argparse
import json
import os

from unittest.mock import patch

import numpy as np

import easygraph as eg


def fixture(n, degree):
    # Rotate a banded graph into sorted CSR. Give some rows one extra
    # endpoint to break regularity. Keep the last transfer block short.
    rows = np.arange(n, dtype=np.int32)
    degrees = degree + (rows % 5 == 1).astype(np.int32)
    ptr = np.r_[0, degrees.cumsum()].astype(np.int32)
    u = np.repeat(rows, degrees)
    offset = np.arange(len(u), dtype=np.int32) - ptr[u]
    start = (u * 13 + 7) % (n - degree - 1)
    ids = start + offset
    w = 1.0 + (u + 7 * ids) % 13
    return ptr, ids, w


def check(n, degree, weighted, device, cpu_only, require_pinned):
    from scipy.sparse import csr_matrix

    ptr, ids, w = fixture(n, degree)
    graph = eg.gpu.from_csr(ptr, ids, w if weighted else None, directed=True)
    options = {"devices": (device,), "graph_id": "page"}
    if weighted:
        prepared = eg.gpu.prepare(graph, weight="weight", **options)
        operation = "weighted_pr"
    else:
        prepared = eg.gpu.prepare(graph, projection="topology", **options)
        operation = "pr"
    if not weighted:
        w.fill(1)
    x = csr_matrix((w, ids, ptr), shape=(n, n))
    denom = np.asarray(x.sum(axis=1)).ravel()
    if not (x.has_canonical_format and len(ids) == x.nnz and np.all(denom > 0)):
        raise AssertionError("Invalid reference CSR")
    record = dict(nodes=n, arcs=len(ids), operation=operation)
    if cpu_only:
        return record
    opts = {
        "EGMGPU_PAGERANK_HOST_TRANSPOSE": "auto",
        "EGMGPU_PAGERANK_TRANSPOSE_ENGINE": "cusparse",
        "EGGPU_HOST_PLAN_THREADS": "2",
    }
    with patch.dict(os.environ, opts), eg.gpu.Session.native(
        {"page": prepared}, devices=(device,)
    ) as session:
        args = dict(tolerance_l1=1e-9, alpha=0.5)
        first = session.query("page", operation, args)
        meta = first.backend_metrics
        facts = meta["cusparse_transpose_original_build"]
        pin = facts["transient_pinned_host_bytes"]
        payload = ptr.nbytes + ids.nbytes + (w.nbytes if weighted else 0)
        if not (
            facts["conversion_performed"]
            and facts["borrowed_index_validation"]
            and facts["d2h_bytes"] == payload == facts["h2d_bytes"]
            and 0 <= pin <= ids.nbytes
            and not facts["temporary_bytes_are_current_resident"]
        ):
            raise AssertionError(facts)
        if degree >= 16 and require_pinned and not pin:
            raise AssertionError("pinned output not exercised")
        other = session.query("page", operation, args)
        if not other.backend_metrics["host_view_cache_hit"]:
            raise AssertionError("host transpose rebuilt")
    value = first.values
    if np.shares_memory(first.values, other.values):
        raise AssertionError("answers overlap")
    np.testing.assert_allclose(value, other.values, rtol=1e-8, atol=1e-12)
    step = (0.5 / n) + 0.5 * (x.T @ (value / denom))
    residual = float(np.linalg.norm(step - value, 1))
    if not (residual <= 2e-9 and abs(value.sum() - 1.0) < 1e-10):
        raise AssertionError((operation, residual))
    return dict(record, temporary_pin=pin, residual=residual, copied=payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--check-inputs", action="store_true")
    parser.add_argument("--require-pinned", action="store_true")
    args = parser.parse_args()
    for size, degree in ((4097, 3), (262147, 16)):
        for weighted in (False, True):
            print(
                json.dumps(
                    check(
                        size,
                        degree,
                        weighted,
                        args.device,
                        args.check_inputs,
                        args.require_pinned,
                    ),
                    allow_nan=False,
                ),
                flush=True,
            )
