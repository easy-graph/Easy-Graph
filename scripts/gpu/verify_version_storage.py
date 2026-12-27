"""Check versioned SSSP and PageRank host storage on real GPUs.

This test compares complete outputs with independent SciPy path distances and
a stochastic matrix residual. It also checks the exact sparse maintenance path.
"""

import argparse
import json
import os

from typing import NamedTuple

import numpy as np

import easygraph as eg


def require(ok, why):
    if not ok:
        raise AssertionError(why)


class Partition(NamedTuple):
    vertices: range
    edges: range
    incoming_bytes: int
    index_bytes: int


def partitions(ptr, columns, parts, indexed):
    degree = np.bincount(columns, minlength=len(ptr) - 1)
    result = []
    for part in parts:
        bounds = part["ownership"]
        lo, hi = bounds["vertex_begin"], bounds["vertex_end"]
        edges = range(int(ptr[lo]), int(ptr[hi]))
        incoming = 8 * int(degree[lo:hi].sum())
        blocks = (incoming + 4095) // 4096 if indexed and incoming >= 1 << 20 else 0
        result.append(Partition(range(lo, hi), edges, incoming, 32 * blocks))
    return result


def storage(layout, columns, changed, active, sparse, digest, route):
    # The packet contains only this commit's changes. A cold upload must
    # restore every replacement still different from the original column.
    commit = dict(
        changed_positions=len(changed),
        copied_array_payload_bytes=0,
        weight_overlay_bytes=0,
        weight_overlay_identity_columns=0,
        weight_overlay_identity_bytes=0,
        weight_bytes_hashed=0,
    )
    rank = dict(
        overlay_bytes=0,
        incoming_detached_bytes=0,
        overlay_encoded_bytes=0,
        materialized_bytes=0,
    )
    reload = dict(
        base_and_full_bytes=0,
        reload_base_bytes=0,
        reload_overlay_bytes=0,
        materialized_bytes=0,
    )
    # The overlay identity includes the tag, the base digest and two uint64s.
    header = len(b"EGGPU-weights-f64-overlay-v1:") + 64 + 16
    minimum = 64 << 10 if digest == "overlay" else 4 << 20
    for part in layout:
        outgoing = 8 * len(part.edges)
        incoming = part.incoming_bytes
        sent = any(i in part.edges for i in changed)
        received = any(int(columns[i]) in part.vertices for i in changed)
        # At most seven slots change in this fixture, well below the
        # density limits on every column meeting its size threshold.
        out_sparse = sparse and outgoing >= minimum
        out_patch = 12 * sum(i in part.edges for i in active) if out_sparse else 0
        # The incoming block index controls digest encoding only. Even a
        # smaller incoming column can keep these sparse replacements.
        in_patch = (
            12 * sum(int(columns[i]) in part.vertices for i in active) if sparse else 0
        )
        commit["weight_overlay_bytes"] += out_patch
        if digest == "overlay" and out_sparse:
            commit["weight_overlay_identity_columns"] += int(bool(out_patch))
            if sent and out_patch:
                commit["weight_overlay_identity_bytes"] += header + out_patch
        elif sent:
            commit["weight_bytes_hashed"] += outgoing
        if sent and not out_sparse:
            commit["copied_array_payload_bytes"] += outgoing
        rank["overlay_bytes"] += in_patch
        if received:
            if not sparse:
                rank["incoming_detached_bytes"] += incoming
            if digest == "overlay" and part.index_bytes and in_patch:
                rank["overlay_encoded_bytes"] += header + in_patch
            if route == "persistent_full" and in_patch:
                rank["materialized_bytes"] += incoming

        # Upload counters span both queries. Materialization is measured
        # only in the PageRank query, which consumes the incoming column.
        for size, patch, pull in (
            (outgoing, out_patch, False),
            (incoming, in_patch, True),
        ):
            reload["base_and_full_bytes"] += size
            if not patch:
                continue
            if route == "lease_sparse" and size >= 4 << 20:
                reload["reload_base_bytes"] += size
                reload["reload_overlay_bytes"] += patch
            elif pull:
                reload["materialized_bytes"] += size
    reload["all_patch_bytes"] = reload["reload_overlay_bytes"]
    return commit, rank, reload


def check_counts(name, actual, expected):
    for field, count in expected.items():
        require(actual[field] == count, (name, field, actual[field], count))


def fixture():
    size = 65536
    offsets = [
        1,
        2,
        13,
        97,
        373,
        527,
        1597,
        3571,
        4096,
        6113,
        7019,
        11131,
        12347,
        19013,
        20021,
        27127,
    ]
    degree = len(offsets)
    ptr = np.arange(0, size * degree + 1, degree, dtype=np.int32)
    columns = (
        np.sort((np.arange(size)[:, None] + offsets) % size, axis=1)
        .astype(np.int32)
        .ravel()
    )
    initial = (np.arange(len(columns)) % 9 + 1).astype(np.float64)
    initial[0] = 29.0
    return ptr, columns, initial


def verify(ids, indexed, sparse, route, digest):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    ptr, columns, initial = fixture()
    size, degree = len(ptr) - 1, int(ptr[1])
    csr = eg.gpu.from_csr(ptr, columns, initial)
    base = csr.prepare(graph_id="root", devices=ids)
    layout = partitions(ptr, columns, base.document["partitions"], indexed)
    index_bytes = sum(part.index_bytes for part in layout)
    records = []
    with eg.gpu.Session.native(
        {"root": base}, devices=ids, route=route, commit_digest=digest
    ) as session:

        def query(name, expected, patch=None):
            matrix = csr_matrix((expected, columns, ptr), shape=(size, size))
            paths = session.query(name, "sssp", {"source": 0})
            np.testing.assert_array_equal(paths.values, dijkstra(matrix, indices=0))
            proof = paths.backend_metrics
            shared = proof["committed_weight_bytes_shared_this_call"]
            scores = session.query(
                name,
                "weighted_pr",
                {"alpha": 0.81, "max_iter": 300, "tolerance_l1": 1e-11},
            )
            require(
                scores.contract.damping == 0.81
                and scores.contract.max_iterations == 300,
                scores.contract,
            )
            x = scores.values
            row = expected.reshape(size, degree).sum(axis=1)
            y = 0.81 * (matrix.T @ (x / row)) + 0.19 / size
            residual = float(np.linalg.norm(y - x, 1))
            require(residual < 1.0001e-11 and abs(x.sum() - 1) < 1.0e-10, residual)
            info = scores.backend_metrics
            counters = [
                row
                for record in (proof, info)
                for row in record["native_dynamic_patch"]["per_device_delta"].values()
            ]
            aliases = sum(v.get("host_mirror_shared_bindings", 0) for v in counters)
            copies = sum(v.get("host_mirror_copy_bytes", 0) for v in counters)
            live = info["native_dynamic_patch"]["after_counters"].values()
            shared_host = sum(v.get("host_mirror_shared_bytes", 0) for v in live)
            host = sum(v.get("host_mirror_live_bytes", 0) for v in live)
            require(host == shared_host and copies == 0, (host, shared_host, copies))
            if not records and route != "persistent_full":
                require(aliases >= len(ids) and shared_host >= initial.nbytes, aliases)
            if route == "persistent_full":
                require(not aliases and not shared_host, (aliases, shared_host))
            index = info["host_weight_block_index_bytes"]
            read = info["host_weight_block_read_bytes_first_prepare"]
            encoded = info["host_weight_overlay_encoded_bytes_first_prepare"]
            require(index == index_bytes, (name, index, index_bytes))
            overlay = info["host_incoming_overlay_bytes"]
            rebuilt = sum(
                d.get("host_overlay_materialized_bytes", 0)
                for d in info["native_dynamic_patch"]["per_device_delta"].values()
            )
            if patch is not None:
                require(shared == initial.nbytes, (shared, initial.nbytes))
                require(
                    info["host_transpose_method"] == "exact_weight_patch",
                    info["host_transpose_method"],
                )
                if digest == "overlay" and sparse:
                    require(read == 0, read)
                else:
                    require(
                        0 < read < initial.nbytes // 10 if index_bytes else read == 0,
                        read,
                    )
                require(
                    proof["weight_delta_rescan_required_this_call"] == (name == "v1"),
                    name,
                )
            records.append(
                {
                    "name": name,
                    "max_error": residual,
                    "shared_bytes": shared,
                    "mirror_aliases": aliases,
                    "mirror_shared_bytes": shared_host,
                    "mirror_copied_bytes": copies,
                    "reload_base_bytes": sum(
                        v.get("weight_reload_base_bytes", 0) for v in counters
                    ),
                    "reload_overlay_bytes": sum(
                        v.get("weight_reload_overlay_bytes", 0) for v in counters
                    ),
                    "base_and_full_bytes": sum(
                        v.get("weight_full_h2d_bytes", 0) for v in counters
                    ),
                    "all_patch_bytes": sum(
                        v.get("patch_h2d_bytes", 0) for v in counters
                    ),
                    "block_index_bytes": index,
                    "overlay_bytes": overlay,
                    "incoming_detached_bytes": info["host_patch_detached_weight_bytes"],
                    "materialized_bytes": rebuilt,
                    "block_read_bytes": read,
                    "overlay_encoded_bytes": encoded,
                    "full_scan": proof["weight_delta_rescan_required_this_call"],
                }
            )
            if patch is not None:
                check_counts(name, records[-1], patch)
            return paths.values.copy(), x.copy()

        first = query("root", initial)
        weights = initial.copy()
        active = set()
        parent = "root"
        session.retain_snapshot("root")
        for version in range(1, 6):
            target = f"v{version}"
            indices = np.array([0, degree * (size // 2 + version), len(columns) - 3])
            values = np.array([3.0, 3.25 + version, 7.5 + 0.1 * version])
            # Only the first commit removes the last instance of the maximum.
            changed = {int(i) for i in indices[weights[indices] != values]}
            weights[indices] = values
            active.update(changed)
            active.difference_update(i for i in changed if weights[i] == initial[i])
            outgoing, incoming, reload = storage(
                layout, columns, changed, active, sparse, digest, route
            )
            edits = [
                (int(i) // degree, int(columns[i]), float(v))
                for i, v in zip(indices, values)
            ]
            commit = session.commit_weights(
                parent, target, base.updates(edits), storage="native_memory"
            )
            check_counts(target, commit, outgoing)
            require(commit["commit_digest"] == digest, commit)
            # Read the exact same committed bytes through the public host API.
            for part, bounds in enumerate(layout):
                begin = bounds.edges.start
                sample = session.partition_array(target, part, "weights", stop=160)
                np.testing.assert_array_equal(
                    sample, weights[begin : min(begin + 160, bounds.edges.stop)]
                )
            query(target, weights, incoming)
            records[-1]["overlay_identity_bytes"] = commit[
                "weight_overlay_identity_bytes"
            ]
            records[-1]["flat_identity_bytes"] = commit["weight_bytes_hashed"]
            records[-1]["outgoing_overlay_bytes"] = commit["weight_overlay_bytes"]
            records[-1]["outgoing_detached_bytes"] = commit[
                "copied_array_payload_bytes"
            ]
            if parent != "root":
                session.drop_snapshot(parent)
            parent = target
        old = query("root", initial)
        np.testing.assert_array_equal(first[0], old[0])
        np.testing.assert_allclose(first[1], old[1], rtol=0, atol=1e-13)
        # A branch with a different parent must not take updates from v5.
        branch = initial.copy()
        branch[1] = 7.125
        session.commit_weights(
            "root",
            "other",
            base.updates([(0, int(columns[1]), float(branch[1]))]),
            storage="native_memory",
        )
        query("other", branch)
        # Revisit the old branch after switching to a new one.
        query("v5", weights)
        np.testing.assert_array_equal(
            session.partition_array("root", 0, "weights", stop=4), initial[:4]
        )
        np.testing.assert_array_equal(
            session.partition_array("other", 0, "weights", stop=4), branch[:4]
        )
        session.release_snapshot("root")
        # With every device view gone, the last two-edge update alone
        # cannot recover v5. Check all seven absolute replacements in both
        # the original and transposed orders, followed by the old graph.
        if sparse:
            session.free_memory()
            require(not session.inventory()["managed_resident_bytes"], "free")
            query("v5", weights)
            check_counts("v5 reload", records[-1], reload)
            restored = query("root", initial)
            np.testing.assert_array_equal(restored[0], first[0])
            np.testing.assert_allclose(restored[1], first[1], rtol=0, atol=1e-13)
    return {
        "devices": ids,
        "indexed": indexed,
        "sparse": sparse,
        "route": route,
        "commit_digest": digest,
        "checks": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=int, nargs="+", default=[1])
    args = parser.parse_args()
    key = "EGGPU_PAGERANK_BLOCK_DIGEST"
    placement = "EGGPU_PAGERANK_SPARSE_HOST"
    outgoing = "EGGPU_HOST_SPARSE_WEIGHTS"
    previous = {k: os.getenv(k) for k in (key, placement, outgoing)}
    receipts = []
    try:
        for width in args.counts:
            for active, sparse, route in (
                (False, False, "lease_sparse"),
                (True, False, "lease_sparse"),
                (True, True, "lease_sparse"),
                (True, True, "persistent_full"),
            ):
                os.environ[key] = str(int(active))
                os.environ[placement] = str(int(sparse))
                os.environ[outgoing] = str(int(sparse))
                for digest in ("flat", "overlay") if sparse else ("flat",):
                    receipts.append(
                        verify(
                            tuple(reversed(range(width))), active, sparse, route, digest
                        )
                    )
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    print(json.dumps(receipts, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
