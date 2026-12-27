"""Verify per-worker lossless FP64 base transfers and their fallback routes."""

import argparse
import hashlib
import json

import numpy as np

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import easygraph as eg


def require(ok, why):
    if not ok:
        raise AssertionError(why)


def counters(session, cap):
    state = session.inventory()
    used = []
    for row in state["per_device"]:
        c = row["counters"]
        value = c["dynamic.transfer_cache_bytes"]
        require(0 <= value <= cap == c["dynamic.transfer_cache_limit"], (value, cap))
        used.append(int(value))
    return sum(used)


def verify(ids, mode):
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
    col = (
        np.sort((np.arange(size)[:, None] + offsets) % size, axis=1)
        .astype(np.int32)
        .ravel()
    )
    root = (np.arange(len(col)) % 9 + 1).astype(np.float64)
    root[::4096] = 255
    if mode == "fractional":
        root[::degree] = 2.5
    cap = {"off": 0, "short": (len(root) // len(ids)) - 1}.get(mode, 4 << 20)
    g = eg.gpu.from_csr(ptr, col, root)
    base = g.prepare(graph_id="base", devices=ids)
    report = []
    retained = []
    with eg.gpu.Session.native(
        {"base": base},
        devices=ids,
        transfer_cache_bytes=cap,
        route="lease_sparse",
        commit_digest="overlay",
    ) as session:
        require(counters(session, cap) == 0, "dirty worker")

        def query(name, expected, packed, changes=0):
            matrix = csr_matrix((expected, col, ptr), shape=(size, size))
            results = []
            records = []
            by_operation = {}
            for op, kw in (
                ("sssp", {"source": 0}),
                (
                    "weighted_pr",
                    {"alpha": 0.81, "max_iter": 300, "tolerance_l1": 1e-11},
                ),
            ):
                answer = session.query(name, op, kw)
                data = answer.backend_metrics["native_dynamic_patch"]
                rows = tuple(data["per_device_delta"].values())
                records.extend(rows)
                by_operation[op] = sum(
                    int(row.get("transfer_packed_h2d_bytes", 0)) for row in rows
                )
                results.append(answer.values)
                require(not answer.values.flags.writeable, name)
            paths, rank = results
            np.testing.assert_array_equal(paths, dijkstra(matrix, indices=0))
            sums = expected.reshape(size, degree).sum(axis=1)
            target = 0.81 * (matrix.T @ (rank / sums)) + 0.19 / size
            error = float(np.linalg.norm(rank - target, 1))
            require(error < 1.001e-11 and abs(rank.sum() - 1) < 1e-10, (name, error))
            retained.append([(v, hashlib.sha256(v).hexdigest()) for v in results])

            def total(field):
                return sum(int(row.get(field, 0)) for row in records)

            sent = total("weight_full_h2d_bytes")
            compressed = total("transfer_packed_h2d_bytes")
            saved = total("transfer_saved_h2d_bytes")
            live = counters(session, cap)
            n = len(root) * 2
            packet = total("patch_h2d_bytes")
            record = {
                "name": name,
                "weights_sent": sent,
                "packed": compressed,
                "saved": saved,
                "packet": packet,
                "used": live,
                "encoded": total("transfer_encoded_host_bytes"),
                "hits": total("transfer_cache_hits"),
                "rejected": total("transfer_inexact_bypasses"),
                "hashes": [sha for _, sha in retained[-1]],
                "max_error": error,
            }
            report.append(record)
            require(sent + saved == n * 8 and saved == 7 * compressed, (name, record))
            required = n // 2 if packed == "rebuild" else (n if packed else 0)
            require(compressed == required, record)
            require(
                by_operation
                == {
                    "sssp": n // 2 if packed else 0,
                    "weighted_pr": n // 2 if packed is True else 0,
                },
                (by_operation, record),
            )
            record["by_operation"] = by_operation
            require(live == (n if packed else 0), record)
            require(packet == changes * 2 * (4 + 8), record)
            require(total("host_overlay_materialized_bytes") == 0, record)
            require(not total("transfer_scratch_misses"), record)
            require(
                all(
                    "transfer_cache_bytes" not in row
                    and "transfer_cache_limit" not in row
                    for row in records
                ),
                record,
            )
            return record

        enabled = mode == "exact"
        query("base", root, False)
        for i in range(2):
            session.free_memory("base")
            r = query("base", root, enabled)
            require(r["encoded"] == (2 * len(root) if enabled and i == 0 else 0), r)
            require(r["hits"] == (2 * len(ids) if enabled and i == 1 else 0), r)
            require(r["rejected"] == (2 * len(ids) if mode == "fractional" else 0), r)
        session.free_memory(dry_run=True)
        require(counters(session, cap) == (2 * len(root) if enabled else 0), mode)
        if enabled:
            w = root.copy()
            for v in range(1, 4):
                parent = "v" + str(v - 1) if v > 1 else "base"
                session.free_memory(parent)
                points = [v, len(w) - v]
                values = [0.25 * v, 7.875 + v]
                w[points] = values
                changes = [(int(p) // degree, int(col[p]), float(w[p])) for p in points]
                session.commit_weights(
                    parent, "v" + str(v), base.updates(changes), storage="native_memory"
                )
                r = query("v" + str(v), w, True, 2 * v)
                require(r["hits"] == len(ids) * 2, r)
            session.free_memory("v3")
            # The pull planner evicts the predecessor's host plan on
            # commit. Returning to the root rebuilds its incoming column.
            # Outgoing storage still matches. The new pull allocation must
            # pass through ordinary first-use admission, even with the
            # same values. Do not trust addresses or graph names alone.
            reloaded = query("base", root, "rebuild")
            require(reloaded["hits"] == len(ids) and not reloaded["encoded"], reloaded)
            require(reloaded["hashes"] == report[0]["hashes"], reloaded)
        session.free_memory()
        require(counters(session, cap) == 0, mode)
        query("base", root, False)
    for pair in retained:
        for values, digest in pair:
            require(
                hashlib.sha256(values).hexdigest() == digest, "changed returned array"
            )
    return {"devices": ids, "case": mode, "capacity": cap, "records": report}


def verify_workflow(ids):
    n = 65536
    degree = 16
    row = np.arange(0, n * degree + 1, degree, dtype=np.int32)
    col = (np.arange(n)[:, None] + np.arange(1, degree + 1)) % n
    col = np.sort(col, axis=1).astype(np.int32).ravel()
    cost = np.arange(len(col), dtype=np.uint8) % 11 + 1
    g = eg.gpu.from_csr(row, col, cost)
    expected = dijkstra(csr_matrix((cost, col, row), shape=(n, n)), indices=0)
    answer = eg.gpu.run(
        g,
        ["sssp"],
        backend="native",
        devices=ids,
        cycles=4,
        cache_bytes=0,
        transfer_cache_bytes=4 << 20,
        source=0,
        output="array",
    )
    require(len(answer.steps) == 4, "wrong step count")
    for cycle, step in enumerate(answer.steps):
        require(step.backend == "native" and step.devices == ids, step)
        require(
            (step.cycle, step.graph_index, step.operation, step.solver)
            == (cycle, 0, "sssp", "sssp"),
            step,
        )
        np.testing.assert_array_equal(step.value, expected[None, :])
    totals = {
        "weight_full_h2d_bytes": len(col) * 19 // 2,
        "transfer_packed_h2d_bytes": len(col) * 3 // 2,
        "transfer_pair_bytes": len(col) * 3 // 2,
        "transfer_paired_values": len(col) * 3,
        "transfer_saved_h2d_bytes": len(col) * 45 // 2,
        "transfer_encoded_host_bytes": len(col) // 2,
        "peak_transfer_cache_bytes": len(col) // 2,
        "transfer_cache_hits": 2 * len(ids),
        "transfer_packed_uploads": 3 * len(ids),
    }
    for key, count in totals.items():
        require(count == answer.cache.get(key), (key, count, answer.cache))
        if key == "peak_transfer_cache_bytes":
            samples = [s.transfer_cache_bytes for s in answer.steps]
            require(
                samples == [0, len(col) // 2, len(col) // 2, len(col) // 2], samples
            )
        else:
            require(count == sum(getattr(step, key) or 0 for step in answer.steps), key)
    return {"devices": ids, "case": "workflow", "counters": totals}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", nargs="+", type=int, choices=(1, 2), default=[1])
    args = parser.parse_args()
    for count in args.counts:
        for mode in ("off", "short", "fractional", "exact"):
            record = verify(tuple(range(count)), mode)
            print(json.dumps(record, allow_nan=False), flush=True)
        print(
            json.dumps(verify_workflow(tuple(range(count))), allow_nan=False),
            flush=True,
        )


if __name__ == "__main__":
    main()
