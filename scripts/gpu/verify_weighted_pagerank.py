"""Verify incremental weighted PageRank, including changes to dangling rows.

This test needs a CUDA-enabled installation. Run once per requested group,
and optionally repeat with EGGPU_PAGERANK_WEIGHT_PATCH=0 to compare the
initial transpose path. Each iteration checks a dense CPU linear solve.
"""

import argparse
import json
import os

import cpp_easygraph as cpp
import numpy as np

from verify_exchange import solve

import easygraph as eg


def verify(devices, steps):
    rng = np.random.default_rng(8711)
    n = 96
    # Include reciprocal edges, loops, a high in-degree vertex, an empty row,
    # and one row with only a remote edge. Partition order differs from CSR.
    mask = rng.random((n, n)) < 0.16
    mask[:, 5] = True
    mask[0] = False
    mask[0, n - 1] = True
    mask[-2] = False
    mask[6, 6] = True
    source, dest = np.nonzero(mask)
    r = np.cumsum(np.r_[0, mask.sum(axis=1)], dtype=np.int32)
    matrix = mask * rng.uniform(0.25, 2.0, size=mask.shape)
    old = matrix.copy()
    snap = eg.gpu.from_csr(r, dest.astype(np.int32), matrix[source, dest]).prepare(
        graph_id="origin", devices=devices
    )
    patched = os.environ.get("EGGPU_PAGERANK_WEIGHT_PATCH") != "0"
    receipts = []
    with eg.gpu.Session.native({"s0": snap}, devices=devices) as session:

        def query(key, expected):
            answer = session.query(key, "weighted_pr", {"tolerance_l1": 1e-12})
            np.testing.assert_allclose(
                answer.values, solve(expected), rtol=0, atol=1e-11
            )
            if answer.values.flags.writeable or not answer.values.flags.owndata:
                raise AssertionError("output must own its host storage")
            return answer

        original = query("s0", old)
        initial = original.backend_metrics
        borrowed = initial["host_pr_borrowed_topology_bytes"]
        dense = initial["host_pr_borrowed_weight_bytes"]
        expanded = initial["host_pr_expanded_weight_bytes"]
        if (
            initial["host_view_cache_hit"]
            or borrowed < (len(dest) + n + 1) * 4
            or dense != len(dest) * 8
            or expanded
        ):
            raise AssertionError((borrowed, dense, expanded))
        for i in range(steps):
            edges = rng.choice(len(source) - 1, size=12, replace=False) + 1
            matrix[source[edges], dest[edges]] = rng.uniform(0.01, 3.0, size=len(edges))
            # Setting this edge to zero creates a new dangling row. A later
            # positive value must clear it without changing the topology.
            matrix[0, -1] = 0.0 if i % 2 == 0 else 2.0
            changes = [
                (int(source[j]), int(dest[j]), float(matrix[source[j], dest[j]]))
                for j in edges
            ]
            changes.append((0, n - 1, float(matrix[0, -1])))
            previous, current = f"s{i}", f"s{i + 1}"
            session.commit_weights(
                previous, current, snap.updates(changes), storage="native_memory"
            )
            answer = query(current, matrix)
            meta = answer.backend_metrics
            deltas = meta["native_dynamic_patch"]["per_device_delta"]
            traffic = {
                k: sum(d.get(k, 0) for d in deltas.values())
                for k in (
                    "patch_h2d_bytes",
                    "weight_full_h2d_bytes",
                    "host_diff_bytes",
                    "native_packet_exact_base_accepted",
                    "native_packet_validated_positions",
                )
            }
            method = meta["host_transpose_method"]
            plans = cpp.cpp_egmgpu_partitioned_state_stats(devices=devices)[
                "prepared_pagerank_host_views"
            ]
            if plans != 1 or (method == "exact_weight_patch") != patched:
                raise AssertionError((plans, method, patched))
            if (
                traffic["patch_h2d_bytes"] != 12 * len(changes)
                or traffic["weight_full_h2d_bytes"]
            ):
                raise AssertionError(traffic)
            if patched and (
                traffic["host_diff_bytes"]
                or traffic["native_packet_validated_positions"] != len(changes)
            ):
                raise AssertionError(traffic)
            shared = meta["host_patch_shared_csr_bytes"]
            detached = meta["host_patch_detached_weight_bytes"]
            overlay = meta["host_incoming_overlay_bytes"]
            expected = 4 * (n + len(devices) + len(dest)) if patched else 0
            # Each edited column can keep an overlay or detach a dense copy.
            if (
                shared != expected
                or detached + overlay > len(dest) * 8
                or bool(detached or overlay) != patched
            ):
                raise AssertionError((shared, expected, detached, overlay))
            receipts.append(
                dict(
                    step=i + 1,
                    method=method,
                    plans=plans,
                    shared_csr=shared,
                    detached_weights=detached,
                    overlay_bytes=overlay,
                    **traffic,
                )
            )
        previous = query("s0", old)
        np.testing.assert_array_equal(previous.values, original.values)
        # A divergent child is relative to s0, never the last published child.
        other = old.copy()
        other[6, 6] += 1.25
        session.commit_weights(
            "s0", "branch", snap.updates([(6, 6, other[6, 6])]), storage="native_memory"
        )
        query("branch", other)
        query(f"s{steps}", matrix)
    return {
        "devices": devices,
        "borrowed_topology": borrowed,
        "borrowed_weights": dense,
        "steps": receipts,
        "status": "pass",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=int, nargs="+", default=[1])
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()
    if args.steps < 1 or any(n < 1 or n > 8 for n in args.counts):
        parser.error("expected positive steps and one to eight allocated devices")
    print(json.dumps([verify(tuple(range(n)), args.steps) for n in args.counts]))
