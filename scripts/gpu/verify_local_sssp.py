"""Check single-owner delta stepping and tile exhaustion against heap Dijkstra."""

if not __debug__:
    raise RuntimeError("Verification requires assertions (no -O or PYTHONOPTIMIZE)")

import argparse
import json
import os
import tempfile

from contextlib import contextmanager
from pathlib import Path

import numpy as np

from verify_bucket_queue import dijkstra
from verify_bucket_queue import graph_for

import easygraph as eg

from easygraph.gpu.io import write_partitioned_csr


@contextmanager
def local(enabled):
    key = "EGGPU_SSSP_LOCAL_ROUNDS"
    old = os.environ.get(key)
    try:
        os.environ[key] = str(int(enabled))
        yield
    finally:
        if old is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = old


def custom(case):
    n = 4099 if case == "tiles" else 8199
    rows = [{} for _ in range(n)]
    if case == "tiles":
        # Even 512-edge tiles need 256 * 9 slots, more than the 1985 available.
        hubs = range(1, 257)
        rows[0] = dict.fromkeys(hubs, 0)
        for u in hubs:
            rows[u] = {v: 1 + (v + 3 * u) % 16 for v in range(n)}
            # Keep unique zero-cost targets on both sides of the split.
            rows[u][300 + u] = rows[u][3800 + u] = 0
            # At 256 edges per tile, 1985 = 116 * 17 + 13. Whichever hub
            # gets the last slot must process its own target in [3072, 3328).
            rows[u][3071 + u] = 0
        rows[0][n - 1] = 16
        rows[n // 2] = {0: 0, 258: 16}
        rows[n - 1] = {0: 16}
    elif case == "stale":
        # All future entries become stale in three consecutive rounds.
        # The only live member of the next bucket is a stricter improvement.
        for i in range(1, n - 1):
            rows[0][i] = 16
            rows[1][i] = i % 14 + 1
        rows[0][1] = 0
        rows[1][n - 1] = 16
        rows[2][3] = rows[3][2] = 0
    elif case == "checkpoints":
        # Keep b+1 live for the entire zero-weight chain in b. Cross
        # checkpoints with stale entries and a later nonempty bucket.
        for i in range(n - 1):
            rows[i][i + 1] = 0 if i < n - 5 else 16
            rows[i][n - 1] = 16
            if i + 2 < n - 5:
                rows[i][i + 2] = 16
        rows[0][n - 2] = 16
    elif case == "boundary":
        for i in range(n - 1):
            rows[i][i + 1] = 16
        rows[n - 1][0] = 0
    else:
        raise ValueError(case)
    ptr = np.r_[0, np.cumsum([len(entry) for entry in rows])]
    col = [v for row in rows for v in sorted(row)]
    weights = [row[v] for row in rows for v in sorted(row)]
    return rows, eg.gpu.from_csr(ptr, col, weights)


def check_graph(graph, rows, case, devices, compact, require):
    records = []
    with tempfile.TemporaryDirectory() as tmp:
        if compact:
            value = write_partitioned_csr(
                graph, Path(tmp) / "csr", devices=devices, graph_id="g"
            )
            session = eg.gpu.Session.native_static({"g": value}, devices=devices)
        else:
            value = eg.gpu.prepare(
                graph, weight="weight", devices=devices, graph_id="g"
            )
            session = eg.gpu.Session.native({"g": value}, devices=devices)
        with session as s:
            for src in (0, len(rows) // 2, len(rows) - 1):
                reference = dijkstra(rows, src)
                expected_buckets = len(
                    np.unique(np.floor(reference[np.isfinite(reference)] / 16))
                )
                valid = case not in ("heavy", "fraction", "small")
                for enabled in (True, False, True):
                    with local(enabled):
                        result = s.query("g", "sssp", {"source": src})
                    np.testing.assert_array_equal(result.values, reference)
                    data = result.backend_metrics
                    batches = data["sssp_local_batches"]
                    if not enabled or not valid:
                        assert not batches
                    elif require:
                        assert batches, (case, devices, compact)
                    if batches:
                        active = data["execution_policy_effective"]
                        assert active["grid_blocks"] > 0
                        if case == "tiles":
                            assert active["tile_edges"] in (128, 256, 512)
                            assert (
                                data["sssp_sync_version"]
                                == "cooperative_grid_delta16_tiles_v1"
                            )
                        future = data["sssp_two_bucket"]
                        assert future["used"] and future["additional_device_bytes"] == 0
                        assert 0 <= future["vertices_promoted"] < len(rows)
                        assert data["bucket_rounds"] == expected_buckets
                        if case in ("boundary", "checkpoints") and not src:
                            assert batches >= 4
                    records.append(
                        {
                            "case": case,
                            "device": devices[0],
                            "compact": compact,
                            "src": src,
                            "enabled": enabled,
                            "batches": batches,
                            "buckets": data["bucket_rounds"],
                        }
                    )
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--require-local", action="store_true")
    args = p.parse_args()
    records = []
    for case in (
        "chain",
        "tiles",
        "boundary",
        "checkpoints",
        "stale",
        "zero",
        "promote",
        "random",
        "small",
        "heavy",
        "fraction",
    ):
        if case in ("tiles", "boundary", "checkpoints", "stale"):
            rows, graph = custom(case)
        else:
            rows, graph = graph_for(case, 4095 if case == "small" else 4099)
        for compact in (False, True):
            if case == "fraction" and compact:
                continue
            records += check_graph(
                graph, rows, case, (args.device,), compact, args.require_local
            )
    print(json.dumps(records, allow_nan=False))


if __name__ == "__main__":
    main()
