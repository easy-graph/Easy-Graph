"""Compare exact device weights after versioning and explicit reloads."""
import argparse
import hashlib
import json

from time import perf_counter

import numpy as np

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import easygraph as eg


def check(condition, message):
    if not condition:
        raise AssertionError(message)


def verify(devices, digest, *, require_packed=False, read_only=False):
    n, degree = 131072, 16
    ptr = np.arange(0, n * degree + 1, degree, dtype=np.int32)
    hops = np.array(
        [
            1,
            2,
            17,
            32,
            53,
            223,
            521,
            883,
            2501,
            3379,
            4999,
            7919,
            29999,
            39841,
            68237,
            70231,
        ]
    )
    edges = (np.arange(n)[:, None] + hops) % n
    col = np.sort(edges, axis=1).astype(np.int32).ravel()
    cost = np.random.default_rng(391).integers(0, 256, len(col), dtype=np.uint8)
    original = cost.astype(np.float64)
    graph = eg.gpu.from_csr(ptr, col, cost, directed=True)
    base = graph.prepare(graph_id="root", devices=devices)
    meta = [
        base._native.partition(i).host_storage["weights_float64"]
        for i in range(len(devices))
    ]
    compact = all(r.get("base_encoding") == "uint8" for r in meta)
    if require_packed:
        check(
            compact,
            "Byte columns require the accelerated hash and at least 2^20 edges per"
            " partition",
        )
    results, snapshots = [], []

    def state_bytes():
        return sum(
            base._native.partition(i)
            .host_storage["weights_float64"]
            .get("host_capacity_bytes", row["bytes"])
            for i, row in enumerate(meta)
        )

    def save(a):
        snapshots.append((a, hashlib.sha256(a).hexdigest()))

    copies = []
    for t in range(2):
        updated = (copies[-1] if copies else original).copy()
        # One edit per half, including a legal, positive subunit. Same
        # positions in both versions exercise replacement, not accumulation.
        updated[4] = 0.125 * (t + 1)
        updated[-3] = 300.25 + t
        copies.append(updated)
    versions = {
        "root": original,
        "left": copies[0],
        "right": copies[1],
        "restore": original,
    }
    reference = {}
    for key, expected in versions.items():
        matrix = csr_matrix((expected, col, ptr), shape=(n, n))
        reference[key] = dijkstra(matrix, indices=0)
    check(all(np.isfinite(reference["root"])), "graph is not connected")
    manager = eg.gpu.Session.native_static if read_only else eg.gpu.Session.native
    options = {} if read_only else dict(commit_digest=digest, route="lease_sparse")
    with manager({"root": base}, devices=devices, **options) as session:

        def query(key, *, full=False, rank=False):
            start = perf_counter()
            answer = session.query(key, "sssp", {"source": 0})
            elapsed = 1000 * (perf_counter() - start)
            metrics = answer.backend_metrics
            check(
                metrics["weight_encoding"] == ("u8_exact" if read_only else "f64"), key
            )
            check(
                metrics["weight_device_bytes"] == len(col) * (1 if read_only else 8),
                key,
            )
            check(not answer.values.flags.writeable, key)
            np.testing.assert_array_equal(answer.values, reference[key])
            save(answer.values)
            info = {
                "key": key,
                "ms": elapsed,
                "sha": snapshots[-1][1],
                "storage": state_bytes(),
                "encoding": metrics["weight_encoding"],
            }
            if not read_only:
                rows = metrics["native_dynamic_patch"]["per_device_delta"].values()
                for k in (
                    "weight_full_h2d_bytes",
                    "transfer_packed_h2d_bytes",
                    "transfer_saved_h2d_bytes",
                    "patch_h2d_bytes",
                    "weight_reload_overlay_bytes",
                    "patch_positions",
                    "native_packet_exact_base_accepted",
                    "lease_reuses",
                ):
                    info[k] = sum(row.get(k, 0) for row in rows)
                check(info["patch_positions"] * 12 == info["patch_h2d_bytes"], info)
                if full:
                    total = (
                        info["weight_full_h2d_bytes"] + info["transfer_saved_h2d_bytes"]
                    )
                    check(total == original.nbytes, info)
                    if require_packed:
                        check(info["transfer_packed_h2d_bytes"] == len(col), info)
            if rank:
                p = session.query(
                    key,
                    "weighted_pr",
                    {
                        "alpha": 0.78,
                        "max_iter": 200,
                        "tolerance_l1": 1e-10,
                    },
                ).values
                save(p)
                values = versions[key]
                sums = values.reshape(n, degree).sum(axis=1)
                graph = csr_matrix((values, col, ptr), shape=(n, n))
                diff = (0.78 * (graph.T @ (p / sums)) + 0.22 / n) - p
                error = float(np.linalg.norm(diff, 1))
                check(error < 1.01e-10 and abs(p.sum() - 1) < 1e-9, (key, error))
                info.update(residual=error)
            results.append(info)

        query("root", full=True)
        if compact and (read_only or require_packed):
            check(state_bytes() == len(col), "unexpected FP64 staging during SSSP")
        if read_only:
            query("root")
        else:
            for old, new in [("root", "left"), ("left", "right"), ("right", "restore")]:
                edits = []
                for index in (4, len(col) - 3):
                    edits.append(
                        (index // degree, int(col[index]), float(versions[new][index]))
                    )
                session.commit_weights(
                    old, new, base.updates(edits), storage="native_memory"
                )
                query(new)
                session.free_memory(new)
                query(new, full=True)
                if compact and require_packed:
                    check(
                        state_bytes() == len(col),
                        (new, "unexpected FP64 staging on reload"),
                    )
            for key in ("left", "right", "root"):
                query(key, rank=True)
    for array, digest_value in snapshots:
        check(
            hashlib.sha256(array).hexdigest() == digest_value,
            "old result was overwritten",
        )
    return dict(
        devices=devices,
        digest=digest,
        compact=compact,
        readonly=read_only,
        observations=results,
        checked=len(snapshots),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--devices", type=int, nargs="+", default=[0])
    parser.add_argument(
        "--require-packed",
        action="store_true",
        help="require both host compression and compact transfer for full reloads",
    )
    args = parser.parse_args()
    devices = tuple(args.devices)
    if (
        not __debug__
        or not 1 <= len(devices) <= 2
        or min(devices) < 0
        or len(set(devices)) != len(devices)
    ):
        parser.error("Use one or two distinct visible ordinals and enable assertions")
    reference = None
    for digest in ("flat", "overlay"):
        data = verify(devices, digest, require_packed=args.require_packed)
        hashes = [row["sha"] for row in data["observations"]]
        check(data["checked"] == 13, "missing version check")
        if reference is None:
            reference = hashes
        check(reference == hashes, "digest modes produced different paths")
        print(json.dumps(data, allow_nan=False), flush=True)
    data = verify(devices, "flat", require_packed=args.require_packed, read_only=True)
    check(
        data["checked"] == 2
        and all(row["sha"] == reference[0] for row in data["observations"]),
        "static and versioned distances differ",
    )
    print(json.dumps(data, allow_nan=False), flush=True)
