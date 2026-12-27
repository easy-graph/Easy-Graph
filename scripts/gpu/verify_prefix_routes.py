"""Exercise the BFS owner prefix and WCC sparse output boundaries.

Run in a fresh process. By default no GPU is touched. Include --counts 1 2
to check these same CSR arrays with the native extension on allocated GPUs.
"""
import argparse
import hashlib
import json
import os

from unittest.mock import patch

import numpy as np

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.csgraph import shortest_path


def fixture(n, tail, directed):
    """Hubs, overlapping neighbours, duplicates, loops and a separate tail."""
    end = n - tail
    row = np.arange(1, end, dtype=np.int32)
    src = np.r_[np.zeros_like(row), row, row[::7], row[::13]]
    dst = np.r_[row, (row - 1) // 2, row[::7], (row[::13] - 1) // 2]
    if tail >= 2:
        branches = np.arange(end + 1, n, 2, dtype=np.int32)
        src = np.r_[src, branches]
        dst = np.r_[dst, branches - 1]
    if not directed:
        src, dst = np.r_[src, dst], np.r_[dst, src]
    order = np.argsort(src, kind="stable")
    ptr = np.r_[0, np.bincount(src, minlength=n).cumsum()].astype(np.int32)
    ids = dst[order].astype(np.int32)
    x = csr_matrix((np.ones(len(ids)), ids, ptr), shape=(n, n))
    count, labels = connected_components(x, directed=directed, connection="weak")
    roots = np.full(count, n)
    np.minimum.at(roots, labels, np.arange(n))
    wcc = roots[labels]
    np.testing.assert_equal(np.count_nonzero(wcc), tail)
    starts = [0, min(119, n - 1), n - 1]
    bfs = shortest_path(
        x, directed=directed, method="D", indices=starts, unweighted=True
    )
    # Native CSR requires sorted unique destinations. Keep the reference
    # above on the original multiset so canonicalization is checked too.
    x.sum_duplicates()
    x.sort_indices()
    return x.indptr, x.indices, wcc, dict(zip(starts, bfs))


def verify_bfs(session, expected, directed, n, width, keep):
    checks, dense, prefixes = 0, 0, set()
    schedules = [
        ("thread", "warp", "compact", 0),
        ("warp", "warp", "direct", 0),
        ("warp", "cta1", "compact", 0),
        ("warp", "cta4", "direct", 0),
    ]
    if not directed:
        schedules += [("warp", "warp", "direct", k) for k in (1, 8, 32)]
    for edge, sparse, route, pull in schedules:
        settings = {
            "EGGPU_BFS_LOCAL_LEVELS": "0",
            "EGMGPU_BFS_EDGE_SCHEDULE": edge,
            "EGMGPU_BFS_SPARSE_SCHEDULE": sparse,
            "EGMGPU_BFS_ROUTE_MODE": route,
            "EGMGPU_BFS_DENSE_DIRECTION": "pull" if pull else "push",
            "EGMGPU_BFS_PULL_LANES": str(pull or 1),
        }
        with patch.dict(os.environ, settings):
            for source, answer in expected.items():
                result = session.query("graph", "bfs", {"source": source})
                stats = result.backend_metrics
                np.testing.assert_array_equal(result.values, answer)
                rows = stats["per_device"]
                skipped = sum(r["omitted_route_prefix_bytes"] for r in rows)
                owners = sum(r["implicit_owner_bytes"] for r in rows)
                halos = sum(r["halo_route_bytes"] for r in rows)
                if not (
                    stats["owner_lookup"] == "validated_prefix"
                    and len(rows) == width
                    and owners == skipped + halos
                    and skipped == n * 4
                    and (width > 1 or halos == 0)
                ):
                    raise AssertionError("inconsistent BFS route accounting")
                levels = [int(t["active_vertices"]) for t in stats["frontier_trace"]]
                truth = np.bincount(answer[np.isfinite(answer)].astype(np.int64))
                np.testing.assert_array_equal(levels, truth)
                prefixes.add((owners, skipped, halos))
                dense += any(
                    t["frontier_kind"] == "dense" for t in stats["frontier_trace"]
                )
                if not checks:
                    keep.append((result.values, answer))
                checks += 1
    return dict(bfs=checks, dense=dense, bytes=sorted(prefixes))


def verify_wcc(session, expected, directed, width, keep):
    n = len(expected)
    tail = int(np.count_nonzero(expected))
    settings = {
        "EGGPU_WCC_ADAPTIVE_FOREST": "1",
        "EGGPU_HOST_RESULT": "auto",
        "EGGPU_HOST_PLAN_THREADS": "2",
    }
    for scan in ("scalar", "auto"):
        settings["EGGPU_WCC_CERTIFICATE_SCAN"] = scan
        with patch.dict(os.environ, settings):
            result = session.query(
                "graph", "wcc", {"projection": "weak"} if directed else {}
            )
        np.testing.assert_array_equal(result.values, expected)
        stats = result.backend_metrics
        sampled = width == 1 and n >= 65536
        compact = sampled and tail <= n // 16
        if not (
            stats["wcc_sampled_forest"] == sampled
            and stats["wcc_checked_exceptions"] == sampled
            and stats["wcc_compact_output"] == compact
            and stats["wcc_output_logical_bytes"] == 8 * n
        ):
            raise AssertionError((width, n, tail, scan, "incorrect WCC representation"))
        if sampled:
            count = tail if compact else n
            if not (
                stats["wcc_output_nonzero_labels"] == tail
                and stats["wcc_output_d2h_bytes"] == 4 + 8 * count
                and stats["wcc_output_d2h_copies"] == 1 + int(count != 0)
            ):
                raise AssertionError("invalid WCC output size")
        if scan == "scalar":
            keep.append((result.values, expected))
    return dict(wcc=2, compact=compact, result_bytes=stats["wcc_output_d2h_bytes"])


def run(widths, short):
    cases = [
        (65535, 0, False),
        (65536, 0, True),
        (65537, 4096, False),
        (65537, 4097, True),
        (131105, 1, False),
        (131105, 126981, True),
    ]
    if short:
        cases = cases[2:4]
    for n, tail, directed in cases:
        ptr, ids, expected, distances = fixture(n, tail, directed)
        meta = dict(
            n=n,
            nonzero=tail,
            directed=directed,
            arcs=len(ids),
            sha256=hashlib.sha256(ids).hexdigest(),
        )
        if not widths:
            yield meta
            continue
        import easygraph as eg

        try:
            eg.gpu.from_csr([0, 2, 2], [1, 1], directed=True)
        except ValueError as exc:
            if "unique" not in str(exc).lower():
                raise
        else:
            raise AssertionError("accepted duplicate directed CSR entries")
        for width in widths:
            devices = tuple(reversed(range(width)))
            graph = eg.gpu.from_csr(ptr, ids, directed=directed)
            prepared = eg.gpu.prepare(graph, devices=devices, projection="topology")
            keep = []
            with eg.gpu.Session.native({"graph": prepared}, devices=devices) as session:
                bfs = verify_bfs(session, distances, directed, n, width, keep)
                wcc = verify_wcc(session, expected, directed, width, keep)
            for values, truth in keep:
                if values.flags.writeable or not values.flags.owndata:
                    raise AssertionError("lost ownership")
                np.testing.assert_array_equal(values, truth)
            yield dict(meta, devices=devices, **bfs, **wcc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=int, nargs="+", choices=range(1, 9))
    parser.add_argument("--short", action="store_true")
    args = parser.parse_args()
    for record in run(args.counts, args.short):
        print(json.dumps(record, allow_nan=False), flush=True)
