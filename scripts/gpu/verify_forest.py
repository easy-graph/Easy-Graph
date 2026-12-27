"""Validate native weak components on sparse, skewed and dense partitions."""

import argparse
import json
import os

from contextlib import contextmanager

import numpy as np

import easygraph as eg


def build(case):
    # Include non-warp-aligned ranges, isolated vertices, repeated visits
    # to remote components, and rows spanning several warp-sized rounds.
    n = 131119 if case == "wide" else 2053
    arcs = [set() for _ in range(n)]
    mid = n // 2
    if case in ("cut", "local"):
        for i in range(n - 18):
            if case == "cut" or not mid - 1 <= i <= mid + 2:
                arcs[i + 1].add(i)
        for i in range(0, n - 1, 13):
            arcs[i].add(i)
    elif case == "alternate":
        vertices = [z for j in range(53) for z in (j, j + mid + 11)]
        for i in range(1, len(vertices)):
            arcs[vertices[i]].add(vertices[i - 1])
    elif case == "right":
        # Only the first partition points to the second, with no return
        # arcs. The global minima must still reach all remote owners.
        for i in range(n - mid - 3):
            arcs[i].add(mid + 3 + i)
            arcs[i].add(mid + 2 + i)
    elif case == "remote":
        # Remote leaf 0 is the component minimum in the other partition.
        # Alternating owners, several distinct components, and an isolated tail.
        for i in range(mid - 3):
            arcs[mid + 2 + i].add(i)
            arcs[mid + 2 + i].add(i + 3)
    elif case == "wide":
        # The smallest IDs on these cuts exceed the uint16 range.
        for i in range(65536, mid):
            arcs[n - 2 - (i - 65536)].add(i)
            arcs[i].add(i + 31)
    elif case == "skew":
        for i in range(n - 5):
            arcs[0 if i % 2 else mid + 5].add(i)
        arcs[mid + 2].update(range(1, 166))
    else:
        rng = np.random.default_rng(14182)
        for i in range(n - 2):
            for j in rng.integers(0, (n - 2) // 2, size=43):
                arcs[i].add(2 * int(j) + i % 2)
    symmetric = [row.copy() for row in arcs]
    for u, row in enumerate(arcs):
        for v in row:
            symmetric[v].add(u)
    labels = np.full(n, -1)
    for u in range(n):
        if labels[u] != -1:
            continue
        todo = [u]
        labels[u] = u
        while todo:
            for v in symmetric[todo.pop()]:
                if labels[v] < 0:
                    labels[v] = u
                    todo.append(v)
    ptr = np.r_[0, np.cumsum([len(row) for row in arcs])]
    ids = [node for row in arcs for node in sorted(row)]
    return ptr, ids, labels


@contextmanager
def adaptive(enabled, wire):
    options = {
        "EGGPU_WCC_ADAPTIVE_FOREST": str(int(enabled)),
        "EGGPU_WCC_LABEL_WIRE": wire,
    }
    previous = {key: os.environ.get(key) for key in options}
    os.environ.update(options)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def check(width, case):
    devices = tuple(reversed(range(width)))
    ptr, ids, expected = build(case)
    g = eg.gpu.from_csr(ptr, ids)
    prepared = eg.gpu.prepare(g, devices=devices, projection="weak")
    inputs = {"sym": prepared}
    inputs["out"] = eg.gpu.prepare(g, devices=devices, projection="topology")
    result = []
    with eg.gpu.Session.native(inputs, devices=devices) as s:
        for name in inputs:
            iterations = None
            for new, wire in (
                (False, "u32"),
                (True, "u64"),
                (True, "auto"),
                (False, "u64"),
                (True, "u32"),
            ):
                with adaptive(new, wire):
                    answer = s.query(
                        name, "wcc", {"projection": "weak"} if name == "out" else {}
                    )
                np.testing.assert_array_equal(answer.values, expected)
                fields = answer.backend_metrics
                if fields["adaptive_forest"] != new:
                    raise AssertionError(fields["adaptive_forest"])
                replicas = name == "out" and width > 1
                if fields["root_label_exchange"] != ((new or replicas) and width > 1):
                    raise AssertionError(fields["root_label_exchange"])
                if fields["replica_min_exchange"] != replicas:
                    raise AssertionError("Incorrect exchange path")
                needed = fields["iterations"] * fields["halo_values_per_direction"] * 8
                needed *= 2 if replicas else 1
                if fields["logical_communication_bytes"] != needed:
                    raise AssertionError("Communication accounting")
                narrow = width > 1 and wire != "u64"
                size = 4 if narrow else 8
                encoded = needed // 8 * size
                staged = fields["communication_backend"] == "host_staging"
                required_host = (
                    fields["halo_values_per_direction"] * size if staged else 0
                )
                for key, value in (
                    ("wire_format", "u32_exact" if narrow else "u64"),
                    ("wire_value_bytes", size),
                    ("wire_payload_bytes", encoded),
                    ("wire_saved_bytes", needed - encoded),
                    ("physical_transfer_bytes", encoded * (2 if staged else 1)),
                ):
                    if fields[key] != value:
                        raise AssertionError((key, fields[key], value))
                if fields["wcc_pinned_routes"]["required_host_bytes"] != required_host:
                    raise AssertionError("Staged route storage")
                if replicas and fields["boundary_representation"] != "replica":
                    raise AssertionError("Expected a distributed all-arcs forest")
                if iterations is None:
                    iterations = fields["iterations"]
                if iterations != fields["iterations"]:
                    raise AssertionError((iterations, fields["iterations"]))
                result.append(
                    {
                        "kind": name,
                        "optimized": new,
                        "wire": wire,
                        "physical_transfer_bytes": fields["physical_transfer_bytes"],
                        "iterations": iterations,
                        "boundary": fields["boundary_representation"],
                        "rows": [
                            {
                                "edges": row["boundary_edge_count"],
                                "layout": row["boundary_mode"],
                                "grouped": row["sparse_row_union"],
                                "owner_bytes": row["implicit_owner_bytes"],
                            }
                            for row in fields["per_device"]
                        ],
                    }
                )
    return {"width": width, "case": case, "checks": result}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--counts", type=int, nargs="+", default=[1])
    parser.add_argument(
        "--check-inputs",
        action="store_true",
        help="Verify every generated graph and label vector with SciPy on the CPU",
    )
    args = parser.parse_args()
    cases = ["cut", "local", "alternate", "skew", "dense", "right", "remote", "wide"]
    if args.check_inputs:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        for name in cases:
            row, col, labels = build(name)
            n = len(eg.gpu.from_csr(row, col))
            matrix = csr_matrix((np.ones(len(col)), col, row), shape=(n, n))
            count, partition = connected_components(
                matrix, directed=True, connection="weak"
            )
            roots = np.full(count, n, dtype=np.int32)
            np.minimum.at(roots, partition, np.arange(n, dtype=np.int32))
            np.testing.assert_array_equal(labels, roots[partition])
        print(json.dumps({"cases": cases, "graphs": len(cases)}))
        return
    print(json.dumps([check(w, case) for w in args.counts for case in cases]))


if __name__ == "__main__":
    main()
