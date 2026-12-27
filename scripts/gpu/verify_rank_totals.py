"""Check a weighted PageRank total column across commits and a live reader."""

import argparse
import json
import os

from unittest.mock import patch

import numpy as np

from scipy.sparse import csr_matrix

import easygraph as eg


def suite(ids, route, storage):
    n = 4103
    degree = 11
    row = np.arange(0, n * degree + 1, degree, dtype="i4")
    col = (
        np.sort((np.arange(n)[:, None] + np.arange(1, degree + 1)) % n, axis=1)
        .ravel()
        .astype("i4")
    )
    base = (1 + np.arange(len(col)) % 29).astype("f8")
    g = eg.gpu.from_csr(row, col, base, directed=True)
    graph = g.prepare(graph_id="A", devices=ids)
    reports = []
    with eg.gpu.Session.native(
        {"A": graph}, devices=ids, route=route, commit_digest=storage
    ) as s:

        def run(name, w):
            answer = s.query(name, "weighted_pr", {"tolerance_l1": 1.0e-12})
            x = answer.values
            p = csr_matrix((w, col, row), shape=(n, n))
            total = np.asarray(p.sum(axis=1)).ravel()
            v = np.divide(x, total, out=np.zeros(n), where=total != 0)
            residual = np.abs(
                x - 0.85 * (p.T @ v) - ((0.15 + 0.85 * x[total == 0].sum()) / n)
            ).sum()
            assert residual < 1.001e-12 and abs(x.sum() - 1.0) < 1e-11 and x.min() >= 0
            m = answer.backend_metrics
            assert m["host_rank_sum_column_bytes"] == 8 * n
            stats = m["native_dynamic_patch"]["per_device_delta"].values()

            def size(key):
                return sum(slot.get("rank_sum_" + key, 0) for slot in stats)

            report = dict(
                name=name,
                residual=float(residual),
                changed=m["host_rank_sum_changes_first_prepare"],
                overlay=m["host_rank_sum_overlay_bytes"],
                leases=size("lease_reuses"),
                full=size("weight_full_h2d_bytes"),
                patch=size("patch_h2d_bytes"),
                cow=size("cow_d2d_bytes"),
            )
            reports.append(report)
            return x

        def edit(old, name, w, locations, values):
            modified = w.copy()
            modified[locations] = values
            items = [
                (int(i // degree), int(col[i]), float(modified[i])) for i in locations
            ]
            s.commit_weights(old, name, graph.updates(items), storage="native_memory")
            return modified

        initial = run("A", base)
        saved = initial.copy()
        s.query("A", "sssp", {"source": 0})
        with s.snapshot_lease("A") as reader:
            before = reader.read_weights()["per_view"]
            # A dangling row and a remote change. Each affects one row.
            b = edit(
                "A",
                "B",
                base,
                list(range(degree)) + [len(base) - 1],
                [0.0] * degree + [105.0],
            )
            run("B", b)
            assert reports[-1]["changed"] == 2
            if route != "persistent_full":
                assert (
                    reports[-1]["cow"] == 8 * n and reports[-1]["patch"] == 24
                ), reports[-1]
                assert reports[-1]["leases"] == 0
            after = reader.read_weights()["per_view"]
            assert len(before) == len(after) == 2 * len(ids)
            for original, current in zip(before, after):
                np.testing.assert_array_equal(original["values"], current["values"])
            np.testing.assert_array_equal(run("A", base), saved)
        # Read B again, then return the two totals to their original values.
        run("B", b)
        c = edit(
            "B",
            "C",
            b,
            list(range(degree)) + [len(base) - 1],
            list(base[:degree]) + [base[-1]],
        )
        np.testing.assert_array_equal(run("C", c), saved)
        assert reports[-1]["overlay"] == 0
        d = edit("C", "D", c, [0, 1], [c[1], c[0]])
        run("D", d)
        assert reports[-1]["changed"] == 0 and not reports[-1]["patch"]
        e = edit("D", "E", d, [1, 2, 3], [0.125, 0.25, 0.3])
        run("E", e)
        assert reports[-1]["changed"] == 1
        if route == "lease_sparse":
            assert reports[-1]["leases"] == 1 and reports[-1]["patch"] == 12, reports
        # Force a dense fallback, and compare the prior sparse version after eviction.
        loc = np.arange(0, n * degree, degree)
        f = edit("E", "F", e, loc, np.full(n, 7.37))
        run("F", f)
        assert reports[-1]["changed"] == n and reports[-1]["overlay"] == 0
        run("E", e)
        np.testing.assert_array_equal(run("A", base), saved)
    np.testing.assert_array_equal(initial, saved)
    return dict(
        devices=ids,
        route=route,
        storage=storage,
        n=n,
        checks=reports,
        leases=2 * len(ids),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=int, nargs="+", required=True)
    ids = tuple(parser.parse_args().devices)
    if len(set(ids)) != len(ids) or min(ids) < 0:
        parser.error("Use distinct logical devices")
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    with patch.dict(
        os.environ,
        {
            "EGGPU_PAGERANK_ROW_SUMS": "1",
            "EGGPU_PAGERANK_WEIGHT_PATCH": "1",
            "EGGPU_PAGERANK_SPARSE_HOST": "1",
        },
    ):
        for mode in ("flat", "overlay"):
            for route in ("lease_sparse", "lazy_sparse_cow", "persistent_full"):
                print(json.dumps(suite(ids, route, mode), allow_nan=False), flush=True)
