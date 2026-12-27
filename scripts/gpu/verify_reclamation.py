"""Compare referenced and physically released memory on allocated CUDA devices."""

import argparse
import json
import tempfile

from pathlib import Path

import numpy as np

from verify_lifecycle import check
from verify_lifecycle import distances
from verify_lifecycle import graph
from verify_lifecycle import require
from verify_lifecycle import residual
from verify_lifecycle import traffic

import easygraph as eg


def checked_size(session):
    """Independently recompute references, unique bytes and both unions."""
    state = session.inventory()
    total = 0
    for row in state["per_device"]:
        device = row["device_id"]
        allocations = row["allocations"]
        owners = {o["owner_id"]: o for o in row["owners"]}
        require(len(owners) == len(row["owners"]), "Duplicate holder")
        seen = set()
        for item in allocations:
            address = item["pointer"]
            generation = item["allocation_generation"]
            require(
                address == hex(int(address, 16))
                and item["device_id"] == device
                and item["allocation_id"] == f"{device}:{address}:{generation}",
                "Allocation identity",
            )
            require(address not in seen, "Duplicate live allocation")
            seen.add(address)
            ids = item["owners"]
            require(ids == sorted(set(ids)) and set(ids) <= owners.keys(), "Owners")
        for key, holder in owners.items():
            size = sum(b["bytes"] for b in allocations if key in b["owners"])
            require(size == holder["referenced_bytes"], "Holder references")
        for kind, field in [
            ("workspace", "workspace_bytes"),
            ("view", "view_referenced_union_bytes"),
        ]:
            size = sum(
                b["bytes"]
                for b in allocations
                if any(owners[k]["kind"] == kind for k in b["owners"])
            )
            require(size == row[field], field)
        size = sum(b["bytes"] for b in allocations)
        require(size == row["managed_resident_bytes"], "Device allocation union")
        total += size
    require(total == state["managed_resident_bytes"], "Total allocation union")
    return total


def blocked(s, *keys):
    before = checked_size(s)
    try:
        s.free_memory(*keys)
    except RuntimeError:
        require(before == checked_size(s), "Partial release")
        return
    raise AssertionError("Released protected data")


def measure(s, *keys):
    before = checked_size(s)
    plan = s.free_memory(*keys, dry_run=True)
    require(
        "released_bytes" not in plan and before == checked_size(s),
        "Preview changed the registry",
    )
    result = s.free_memory(*keys)
    require(
        result["released_bytes"] == plan["reclaimable_bytes"], "Prediction mismatch"
    )
    require(
        result["before_bytes"] == before
        and before - result["released_bytes"]
        == result["after_bytes"]
        == checked_size(s),
        "Release accounting",
    )
    require(
        result["released_bytes"]
        == result["referenced_bytes"]
        - result["shared_kept_bytes"]
        + result["already_idle_bytes"],
        "Allocation union",
    )
    return result


def verify(devices, path):
    r, c, w = graph(0)
    g = eg.gpu.from_csr(r, c, w)

    def build(name, projection):
        opts = {"devices": devices, "graph_id": name, "projection": projection}
        if path is None:
            return g.prepare(**opts)
        return g.write_partitions(path / name, **opts)

    inputs = {"A": build("original", "stored"), "U": build("edges", "topology")}
    length = len(w) // len(devices)
    after = w.copy()
    after[::length] += 1
    edits = [(i, 0, float(after[i * length])) for i in range(len(devices))]
    reference = distances((r, c, w))
    wanted = distances((r, c, after))
    with eg.gpu.Session.native(inputs, devices=devices) as s:
        require(measure(s)["released_bytes"] == 0, "Nonempty startup")
        original = check(s, "A", "sssp", reference)
        s.retain_snapshot("A")
        s.commit_weights("A", "B", edits, storage="native_memory")
        updated = check(s, "B", "sssp", wanted)
        blocked(s, "A")
        blocked(s)
        s.release_snapshot("A")
        single = measure(s, "A")
        require(
            single["shared_kept_bytes"] > 0 and single["released_bytes"] > 0, single
        )
        revisit = check(s, "B", "sssp", wanted)
        reused = revisit.backend_metrics["resource_management"]
        require(
            reused["new_input_bytes"] == 0 and reused["reused_input_bytes"] > 0,
            "The remaining view must be entirely resident",
        )
        require(
            all(not row["weight_full_h2d_bytes"] for row in traffic(revisit)),
            "Lost surviving weights",
        )
        rank = check(s, "B", "weighted_pr", None)
        residual((r, c, after), rank.values, True)
        with s.snapshot_lease("B"):
            blocked(s, "B")
            blocked(s)
        check(s, "U", "bfs", distances((r, c, w), False))
        all_views = measure(s)
        require(all_views["after_bytes"] == 0, all_views)
        reload = check(s, "B", "sssp", wanted)
        cold = reload.backend_metrics["resource_management"]
        require(
            cold["reused_input_bytes"] == 0
            and cold["new_input_bytes"] == reused["reused_input_bytes"],
            "The cleared view must be fully rebuilt",
        )
        require(
            sum(row["weight_full_h2d_bytes"] for row in traffic(reload)) == len(w) * 8,
            "Missing reload",
        )
        np.testing.assert_array_equal(original.values, reference)
        np.testing.assert_array_equal(updated.values, wanted)
        check(s, "A", "sssp", reference)
    with eg.gpu.Session.native_static(
        inputs, devices=devices, sssp_encoding="f64"
    ) as s:
        check(s, "A", "sssp", reference)
        cleared = measure(s)
        require(cleared["after_bytes"] == 0, cleared)
        check(s, "A", "sssp", reference)
    return {
        "devices": devices,
        "disk": path is not None,
        "single": single,
        "all_views": all_views,
        "static": cleared,
        "reused_input_bytes": reused["reused_input_bytes"],
        "rebuilt_input_bytes": cold["new_input_bytes"],
        "status": "pass",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=int, nargs="+", default=[1])
    args = parser.parse_args()
    results = []
    for width in args.counts:
        if width not in (1, 2, 4, 8):
            parser.error("use a power of two up to eight")
        devices = tuple(range(width))
        with tempfile.TemporaryDirectory() as tmp:
            for path in (None, Path(tmp)):
                results.append(verify(devices, path))
    print(json.dumps(results, allow_nan=False))
