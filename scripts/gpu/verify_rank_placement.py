"""Check worker placement, queries and leases for reversed logical GPU IDs.

Use a CUDA installation with the requested devices allocated to the caller.
A partition keeps its assigned worker even when the list passed to the
session is in a different order. Compare all outputs to CPU references.
"""

import argparse
import json
import tempfile

from pathlib import Path

import numpy as np

from verify_exchange import solve
from verify_lifecycle import distances

import easygraph as eg


def checked_views(rows, base, placement):
    views = {(row["device_id"], row["algorithm"]): row for row in rows}
    if len(views) != len(rows) or len(rows) != 2 * len(placement):
        raise AssertionError("Missing or duplicate leased views")
    # SSSP preserves the outgoing CSR order. PageRank uses incoming rows.
    for rank, device in enumerate(placement):
        if (device, "sssp") not in views or sum(d == device for d, _ in views) != 2:
            raise AssertionError(("Missing leased view", device))
        np.testing.assert_array_equal(
            views[device, "sssp"]["values"].view("u8"),
            base.partition_array(rank, "weights").view("u8"),
            err_msg=f"Partition {rank} belongs on device {device}",
        )
    return views


def verify(placement, group, folder):
    n = 103
    u = np.arange(96)
    # Two directed components, seven isolated vertices, cross-partition edges.
    v = np.stack([(u + k) % 48 + u // 48 * 48 for k in (1, 6, 7, 21)], axis=1)
    v.sort(axis=1)
    matrix = np.zeros((n, n))
    # Distinguish even equal-length partitions with the same repeating costs.
    costs = np.arange(v.size).reshape(v.shape) % 17 + 1
    matrix[u[:, None], v] = costs + u[:, None] / 128
    u, v = np.nonzero(matrix)
    r = np.cumsum(np.r_[0, np.bincount(u, minlength=n)], dtype=np.int32)
    c = v.astype(np.int32)
    w = matrix[u, v]
    source = {"source": 0}
    data = eg.gpu.from_csr(r, c, w)
    base = data.prepare(graph_id="g", devices=placement)

    def build(name, projection):
        options = {"devices": placement, "graph_id": name, "projection": projection}
        if folder is None:
            return data.prepare(**options)
        return data.write_partitions(folder / name, **options)

    inputs = {
        "G": build("g", "stored"),
        "U": build("u", "topology"),
        "W": build("w", "weak"),
    }
    counter = 0
    with eg.gpu.Session.native(inputs, devices=group) as session:

        def compare(name, op, reference):
            nonlocal counter
            parameters = (
                source
                if op in ("bfs", "sssp")
                else ({"tolerance_l1": 1e-12} if op.endswith("pr") else {})
            )
            y = session.query(name, op, parameters)
            if sorted(y.backend_metrics["devices_used"]) != sorted(group):
                raise AssertionError("Missing requested device")
            if op.endswith("pr"):
                np.testing.assert_allclose(y.values, reference, atol=1e-11, rtol=0.0)
            else:
                np.testing.assert_array_equal(y.values, reference)
            counter += 1

        for _ in range(2):
            compare("U", "bfs", distances((r, c, w), False))
            compare("G", "sssp", distances((r, c, w)))
            compare("U", "pr", solve(matrix > 0))
            compare("W", "wcc", np.r_[np.repeat([0, 48], 48), np.arange(96, n)])
            compare("G", "weighted_pr", solve(matrix))
        with session.snapshot_lease("G") as reader:
            before = checked_views(reader.read_weights()["per_view"], base, placement)
            updated = matrix.copy()
            updated[0, 1] += 0.5
            updated[53, 54] += 0.5
            edits = base.updates([(0, 1, updated[0, 1]), (53, 54, updated[53, 54])])
            session.commit_weights("G", "new", edits, storage="native_memory")
            compare("new", "sssp", distances((r, c, updated[u, v])))
            compare("new", "weighted_pr", solve(updated))
            after = checked_views(reader.read_weights()["per_view"], base, placement)
            if before.keys() != after.keys():
                raise AssertionError("Leased views changed")
            for key, a in before.items():
                b = after[key]
                if a["owner_id"] != b["owner_id"]:
                    raise AssertionError("Snapshot owner changed")
                np.testing.assert_array_equal(
                    a["values"].view("u8"), b["values"].view("u8")
                )
        compare("G", "sssp", distances((r, c, w)))
        compare("G", "weighted_pr", solve(matrix))
    return {
        "placement": placement,
        "group": group,
        "files": folder is not None,
        "checked": counter,
        "status": "pass",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", type=int, default=[0, 1])
    args = parser.parse_args()
    devices = tuple(args.devices)
    if len(devices) < 2 or len(set(devices)) != len(devices):
        parser.error("allocate at least two distinct GPUs")
    receipts = []
    reverse = devices[::-1]
    with tempfile.TemporaryDirectory(prefix="eggpu-placement-") as tmp:
        for i, (placement, group) in enumerate(
            ((reverse, reverse), (reverse, devices), (devices, reverse))
        ):
            for path in (None, Path(tmp) / str(i)):
                receipts.append(verify(placement, group, path))
    print(json.dumps(receipts, allow_nan=False))


if __name__ == "__main__":
    main()
