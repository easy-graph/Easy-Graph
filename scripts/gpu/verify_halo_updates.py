"""Check when an exact integer update is safe for weighted PageRank.

Use OMP_WAIT_POLICY=PASSIVE before launching with a clean installed CUDA build.
A row can become dangling, receive repeated edits, or be modified on a
sibling branch after another version has lost its integer-weight proof.
"""

import argparse
import hashlib
import json
import os

from unittest.mock import patch

import numpy as np

import easygraph as eg


def check_row_updates(devices, digest):
    """Change one row repeatedly, create a dangling row and branch from the root."""
    n = 259
    degree = 12
    pointer = np.arange(0, n * degree + 1, degree, dtype=np.int32)
    columns = (
        np.sort((np.arange(n)[:, None] + np.arange(1, degree + 1)) % n, axis=1)
        .astype(np.int32)
        .ravel()
    )
    costs = (1 + np.arange(len(columns), dtype=np.int32) % 29).astype(np.float64)
    graph = eg.gpu.from_csr(pointer, columns, costs, directed=True)
    base = graph.prepare(graph_id="start", devices=devices)
    versions = {"start": costs}
    observations = []
    with eg.gpu.Session.native(
        {"start": base}, devices=devices, commit_digest=digest
    ) as session:

        def check_one(name, edits):
            y = session.query(name, "weighted_pr", {"tolerance_l1": 1e-12})
            meta = y.backend_metrics
            assert meta["exact_sum_edits_first_prepare"] == edits, (
                name,
                edits,
                meta["exact_sum_edits_first_prepare"],
            )
            weights = versions[name]
            x = np.zeros((n, n))
            x[np.arange(n).repeat(degree), columns] = weights
            x[x.sum(axis=1) == 0] = 1.0
            x /= x.sum(axis=1)[:, None]
            v = y.values
            error = np.linalg.norm(0.85 * (x.T @ v) + 0.15 / n - v, ord=1)
            assert np.all(v >= 0) and abs(v.sum() - 1.0) < 1e-10 and error <= 1.0001e-12
            size = meta["host_halo_index_bytes"]
            shared = meta["host_patch_shared_halo_bytes"]
            assert size == meta["halo_values_per_iteration"] * 8
            assert (size > 0) == (len(devices) > 1)
            assert shared == (0 if name == "start" else size), (
                shared,
                size,
                name,
                meta["preparation_method"],
            )
            size_col = meta["host_rank_sum_column_bytes"]
            assert size_col == n * 8, (size_col, n)
            parts = meta["native_dynamic_patch"]["per_device_delta"].values()
            stats = {
                k: sum(r.get("rank_sum_" + k, 0) for r in parts)
                for k in (
                    "patch_h2d_bytes",
                    "weight_full_h2d_bytes",
                    "cow_d2d_bytes",
                    "patch_positions",
                    "lease_reuses",
                    "native_packet_exact_base_accepted",
                )
            }
            assert stats["patch_h2d_bytes"] == stats["patch_positions"] * 12
            observations.append(
                dict(
                    version=name,
                    edits=edits,
                    error=float(error),
                    size=size,
                    shared=shared,
                    sums=stats,
                    changed=meta["host_rank_sum_changes_first_prepare"],
                    sha=hashlib.sha256(v).hexdigest(),
                    method=meta["preparation_method"],
                    transport=meta["halo_exchange"],
                )
            )

        check_one("start", 0)
        for parent, name, patch, edits in [
            ("start", "zero", [(i, 0.0) for i in range(degree)], degree),
            (
                "zero",
                "again",
                [(9, 255.0), (3, 1.0), (0, 13.0), (len(costs) - 2, 0.0)],
                4,
            ),
            ("again", "fraction", [(5, 0.1), (10, 0.2)], 0),
            ("fraction", "descendant", [(1, 12.0)], 0),
            ("descendant", "restored", [(5, 0.0), (10, 0.0)], 0),
        ]:
            new = versions[parent].copy()
            values = []
            for index, value in patch:
                values.append((index // degree, int(columns[index]), value))
                new[index] = value
            session.commit_weights(
                parent, name, base.updates(values), storage="native_memory"
            )
            versions[name] = new
            check_one(name, edits)
        # A float branch cannot revoke the root's certificate.
        y = session.query("start", "weighted_pr", {"tolerance_l1": 1e-12})
        session.commit_weights(
            "start", "too_large", base.updates([(0, 1, 256.0)]), storage="native_memory"
        )
        versions["too_large"] = costs.copy()
        versions["too_large"][0] = 256.0
        check_one("too_large", 0)
        session.query("start", "weighted_pr", {"tolerance_l1": 1e-12})
        session.commit_weights(
            "start", "sibling", base.updates([(0, 1, 255.0)]), storage="native_memory"
        )
        versions["sibling"] = costs.copy()
        versions["sibling"][0] = 255.0
        check_one("sibling", 1)
    return dict(devices=devices, digest=digest, checks=observations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Verification requires Python assertions")
    devices = tuple(args.devices)
    os.environ["EGGPU_PAGERANK_ROW_SUMS"] = "1"
    if min(devices) < 0 or len(set(devices)) != len(devices):
        parser.error("Select distinct nonnegative logical devices")
    for schedule, transport in [
        ("streamed", "peer_gather"),
        ("legacy", "scalar_copy"),
        ("streamed", "host_pinned_parallel"),
        ("streamed", "host_sparse"),
    ]:
        for digest in ("flat", "overlay"):
            env = {
                "EGMGPU_PAGERANK_SCHEDULE": schedule,
                "EGMGPU_PAGERANK_HALO_EXCHANGE": transport,
                "EGMGPU_PAGERANK_SCALAR_REDUCTION": "host",
            }
            with patch.dict(os.environ, env):
                result = check_row_updates(devices, digest)
                result.update(schedule=schedule, transport=transport)
                print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
