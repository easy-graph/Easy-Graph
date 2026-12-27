"""Compare SSSP result transfers against known exact distances on real devices."""

import argparse
import json
import os
import tempfile

from pathlib import Path
from unittest.mock import patch

import numpy as np

import easygraph as eg

from easygraph.gpu.io import write_partitioned_csr


def graph_with_tail(n, steps, cost):
    # Source 0 reaches leaves and a weighted chain. The last node is isolated.
    # The tail is ordered, so each reachable vertex has a known unique path.
    parents = np.zeros(n - 2, dtype=np.int32)
    parents[:steps] = np.arange(steps, dtype=np.int32)
    # Leaves first in row 0, whose neighbors must remain sorted.
    parents[steps:] = 0
    child = np.arange(1, n - 1, dtype=np.int32)
    order = np.argsort(parents, kind="stable")
    row = np.empty(n + 1, dtype=np.int32)
    row[0] = 0
    np.cumsum(np.bincount(parents, minlength=n), out=row[1:])
    weights = np.full(len(child), cost, dtype=np.float64)
    graph = eg.gpu.from_csr(row, child[order], weights)
    expected = np.full(n, cost, dtype=np.float64)
    expected[: steps + 1] = np.arange(steps + 1) * cost
    expected[-1] = np.inf
    return graph, expected


def check(count, steps, cost, width, compact):
    devices = tuple(range(count))
    graph, expected = graph_with_tail(65537, steps, cost)
    with tempfile.TemporaryDirectory() as tmp:
        if compact:
            path = write_partitioned_csr(
                graph, Path(tmp) / "csr", devices=devices, graph_id="g"
            )
            session = eg.gpu.Session.native_static({"g": path}, devices=devices)
        else:
            view = eg.gpu.prepare(graph, weight="weight", devices=devices, graph_id="g")
            session = eg.gpu.Session.native({"g": view}, devices=devices)
        with session as s:
            old = []
            for enabled in (True, False, True):
                with patch.dict(
                    os.environ, {"EGGPU_SSSP_PACK_OUTPUT": str(int(enabled))}
                ):
                    result = s.query("g", "sssp", {"source": 0})
                data = result.backend_metrics
                actual = data["sssp_gather_element_bytes"]
                if actual != (width if enabled else 8) or data[
                    "output_gather_bytes"
                ] != actual * len(graph):
                    raise AssertionError(
                        (count, steps, cost, compact, enabled, actual, width)
                    )
                if result.values.flags.writeable or not result.values.flags.owndata:
                    raise AssertionError("Lost private output ownership")
                old.append(result.values)
    for values in old:
        np.testing.assert_array_equal(values, expected)
    return {
        "count": count,
        "steps": steps,
        "weight": cost,
        "bytes_per_vertex": width,
        "static": compact,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--counts", type=int, nargs="+", default=[1])
    args = p.parse_args()
    records = []
    # The certified simple-path bound alone supports 32 bits here.
    # Contiguous 16-wide buckets can further reduce the transferred width.
    for count in args.counts:
        for steps, cost, width in [
            (1, 0, 1),
            (14, 16, 1),
            (15, 16, 2),
            (20, 16, 2),
            (3, 65535, 4),
            (1, 65536, 8),
            (3, 0.25, 8),
        ]:
            for compact in (False, True):
                if compact and (cost > 255 or cost != int(cost)):
                    continue
                records.append(check(count, steps, cost, width, compact))
        if count == 1:
            for compact in (False, True):
                records.append(check(count, 4100, 16, 4, compact))
    print(json.dumps(records, allow_nan=False))


if __name__ == "__main__":
    main()
