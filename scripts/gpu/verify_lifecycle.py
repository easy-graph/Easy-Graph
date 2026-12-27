"""Verify state transitions against independent host results on visible GPUs.

Run with an installed CUDA-enabled package. The test uses a temporary
directory, makes no network requests and changes no global settings. Protect
an earlier registry view, not a concurrently running kernel, in the COW case.
"""

import argparse
import heapq
import json
import tempfile

from pathlib import Path

import numpy as np

import easygraph as eg


def require(condition, context):
    if not condition:
        raise AssertionError(context)


def graph(seed):
    # Directed, connected, regular out-degree and non-uniform strengths.
    n = 128
    r = np.arange(0, 4 * n + 1, 4, dtype=np.int32)
    u = np.arange(n)[:, None]
    neighbors = (u + [1, 4 + seed, 23 + seed, 101]) % n
    c = np.sort(neighbors, axis=1).ravel().astype(np.int32)
    w = (1 + ((np.arange(len(c)) * 3 + seed) % 7)).astype(np.float64)
    return r, c, w


def distances(graph, weighted=True):
    r, c, w = graph
    distance = np.full(len(r) - 1, np.inf)
    distance[0] = 0
    heap = [(0, 0)]
    while heap:
        cost, u = heapq.heappop(heap)
        if cost > distance[u]:
            continue
        for j in range(r[u], r[u + 1]):
            v = c[j]
            candidate = cost + (w[j] if weighted else 1)
            if candidate < distance[v]:
                distance[v] = candidate
                heapq.heappush(heap, (candidate, int(v)))
    return distance


def residual(graph, rank, weighted):
    r, c, w = graph
    if not weighted:
        w = np.ones_like(w)
    strength = np.add.reduceat(w, r[:-1])
    mass = w * np.repeat(rank / strength, np.diff(r))
    iteration = 0.85 * np.bincount(c, weights=mass, minlength=len(rank))
    iteration += 0.15 / len(rank)
    error = float(np.abs(iteration - rank).sum())
    require(np.min(rank) >= 0 and abs(rank.sum() - 1) < 1e-10, "Rank mass")
    require(error <= 1e-9, ("Rank residual", error))
    return error


def check(session, name, op, expected):
    args = {"source": 0} if op in ("bfs", "sssp") else None
    y = session.query(name, op, args)
    x = y.values
    require(y.backend_metrics["private_output_adopted"], (name, op, "ownership"))
    require(x.flags.owndata and not x.flags.writeable and x.base is None, op)
    if expected is not None:
        np.testing.assert_array_equal(x, expected)
    return y


def traffic(answer):
    from easygraph.gpu._transfers import _transfer_stats

    byte_fields = ("patch_h2d_bytes", "weight_full_h2d_bytes", "cow_d2d_bytes")
    fields = byte_fields + (
        "lease_reuses",
        "patch_positions",
        "native_packet_exact_base_accepted",
    )
    metrics = answer.backend_metrics
    patch = metrics["native_dynamic_patch"]
    delta = patch["per_device_delta"]
    devices = metrics["devices_used"]
    # Workers report counters lazily, but each worker must report a row.
    require(
        delta and delta.keys() == set(devices),
        ("Traffic devices", tuple(delta), devices),
    )
    rows = [{k: delta[d].get(k, 0) for k in fields} for d in sorted(delta)]
    totals = _transfer_stats(patch)
    for key in byte_fields:
        require(totals.get(key, 0) == sum(p[key] for p in rows), key)
    return rows


def require_bytes(rows, sparse=0, full=0, copy=0):
    for row in rows:
        got = (
            row["patch_h2d_bytes"],
            row["weight_full_h2d_bytes"],
            row["cow_d2d_bytes"],
        )
        require(got == (sparse, full, copy), (got, sparse, full, copy, row))


def transitions(paths, devices, mode, count, protect=False, route="lease_sparse"):
    r, c, w = graph(0)
    before = distances((r, c, w))
    after = w.copy()
    length = len(w) // len(devices)
    updates = []
    for d in devices:
        for j in range(max(count, 1)):
            i = d * length + j
            after[i] += int(count > 0)
            updates.append((d, j, float(after[i])))
    target = (r, c, after)
    with eg.gpu.Session.native(
        paths, devices=devices, route=route, output_mode="owned"
    ) as s:
        first = check(s, "A", "sssp", before)
        require_bytes(traffic(first), full=length * 8)
        same = check(s, "A", "sssp", before)
        require_bytes(traffic(same))
        if protect:
            s.retain_snapshot("A")
        receipt = s.commit_weights("A", "D", updates, storage="native_memory")
        require(receipt["positions"] == len(updates), receipt)
        hops = check(s, "U", "bfs", distances(target, False))
        require_bytes(traffic(hops))
        result = check(s, "D", "sssp", distances(target))
        require(result.values.nbytes == before.nbytes, "Output transfer")
        rows = traffic(result)
        require(len(rows) == len(devices), rows)
        if count == 0:
            require_bytes(rows)
        elif count > length // 4 or route == "persistent_full":
            require_bytes(rows, full=length * 8)
        else:
            copy = length * 8 if protect or route == "lazy_sparse_cow" else 0
            require_bytes(rows, sparse=12 * count, copy=copy)
            for row in rows:
                require(row["patch_positions"] == count, row)
                require(row["lease_reuses"] == int(not copy), row)
                require(row["native_packet_exact_base_accepted"] == 1, row)
        old = check(s, "A", "sssp", before)
        if protect:
            require_bytes(traffic(old))
            s.release_snapshot("A")
        rank = check(s, "D", "weighted_pr", None)
        error = residual(target, rank.values, True)
        check(s, "D", "sssp", distances(target))
    np.testing.assert_array_equal(first.values, before)
    np.testing.assert_array_equal(result.values, distances(target))
    require(not np.shares_memory(first.values, same.values), "Results alias")
    return {
        "case": mode,
        "route": route,
        "protected": protect,
        "changed_per_device": count,
        "payload_length": length,
        "sssp": rows,
        "rank_residual": error,
    }


def physical_sharing(paths, devices):
    """Prove physical CSR ownership using real allocation IDs on each device."""
    inputs = {key: paths[key] for key in ("A", "B", "U")}
    shared = []
    with eg.gpu.Session.native(inputs, devices=devices) as session:
        check(session, "A", "sssp", distances(graph(0)))
        check(session, "U", "bfs", distances(graph(0), False))
        for d in session.inventory()["per_device"]:
            views = {
                owner["owner_id"]: owner["algorithm"]
                for owner in d["owners"]
                if owner["kind"] == "view"
            }
            overlaps = [
                a
                for a in d["allocations"]
                if {views[o] for o in a["owners"] if o in views} >= {"bfs", "sssp"}
            ]
            sizes = sorted(int(a["bytes"]) for a in overlaps)
            require(
                (512 // len(devices)) * 4 in sizes, ("missing shared columns", sizes)
            )
            require(
                (128 // len(devices) + 1) * 4 in sizes,
                ("missing shared offsets", sizes),
            )
            shared.append({"device": d["device_id"], "shared_sizes": sizes})
        # Same vertex and edge counts with a different column array must
        # still produce the new distances. Re-read the original afterwards.
        check(session, "B", "sssp", distances(graph(1)))
        check(session, "A", "sssp", distances(graph(0)))
        check(session, "U", "bfs", distances(graph(0), False))
    require(len(shared) == len(devices), "Missing device")
    return shared


def readers(path, devices):
    """An active reader keeps both weighted layouts, verified bit for bit."""
    r, c, w = graph(0)
    target = w.copy()
    per_device = len(w) // len(devices)
    edits = []
    for d in devices:
        idx = d * per_device
        target[idx] += 1
        edits.append((d, 0, float(target[idx])))
    original = distances((r, c, w))
    with eg.gpu.Session.native({"A": path}, devices=devices) as session:
        check(session, "A", "sssp", original)
        old_rank = check(session, "A", "weighted_pr", None)
        residual((r, c, w), old_rank.values, True)
        with session.snapshot_lease("A") as reader:
            before = reader.read_weights()["per_view"]
            require(len(before) == 2 * len(devices), "Missing resident views")
            session.commit_weights("A", "V", edits, storage="native_memory")
            x = check(session, "V", "sssp", distances((r, c, target)))
            require_bytes(traffic(x), sparse=12, copy=per_device * 8)
            y = check(session, "V", "weighted_pr", None)
            residual((r, c, target), y.values, True)
            after = reader.read_weights()["per_view"]
            require(len(after) == len(before), "Lost a leased view")
            for a, b in zip(before, after):
                require(a["owner_id"] == b["owner_id"], "Changed owner")
                require(not b["values"].flags.writeable, "Mutable readout")
                np.testing.assert_array_equal(
                    a["values"].view("u8"), b["values"].view("u8")
                )
                if a["algorithm"] == "sssp":
                    i = a["device_id"] * per_device
                    np.testing.assert_array_equal(a["values"], w[i : i + per_device])
            check(session, "A", "sssp", original)
        require(reader.closed, "Lease survived its context")
        extra = session.snapshot_lease("A")
    require(extra.closed, "Lease survived session close")
    return {
        "views": len(before),
        "bytes_checked": sum(v["values"].nbytes for v in before),
        "sssp": traffic(x),
        "weighted_pr": traffic(y),
    }


def rolling(path, devices):
    """Retiring names bounds the host registry without invalidating output."""
    from easygraph.gpu.session import StaleRequestError

    def rejected(error, method, *args, **kw):
        try:
            method(*args, **kw)
        except error:
            return
        raise AssertionError((method.__name__, "unexpected success"))

    r, c, w = graph(0)
    initial = distances((r, c, w))
    current = "origin"
    plans = 0
    with eg.gpu.Session.native({current: path}, devices=devices) as session:
        result = check(session, current, "sssp", initial)
        check(session, current, "weighted_pr", None)
        with session.snapshot_lease(current):
            rejected(RuntimeError, session.drop_snapshot, current)
        session.retain_snapshot(current)
        rejected(RuntimeError, session.drop_snapshot, current)
        session.release_snapshot(current)
        for step in range(8):
            request = session.request(current, "sssp", {"source": 0})
            target = "R" + str(step)
            w[step] += 3
            changes = [(0, step, float(w[step]))]
            session.commit_weights(current, target, changes, storage="native_memory")
            check(session, target, "sssp", distances((r, c, w)))
            residual(
                (r, c, w), check(session, target, "weighted_pr", None).values, True
            )
            receipt = session.drop_snapshot(current)
            require(receipt["remaining"] == 1, "Unbounded host registry")
            plans += receipt["host_plans"]["sssp"]
            rejected(StaleRequestError, session.execute, request)
            rejected(
                ValueError,
                session.commit_weights,
                target,
                current,
                changes,
                storage="native_memory",
            )
            current = target
        # Drop a version with both views still resident. Never delete input files.
        receipt = session.drop_snapshot(current)
        require(receipt["remaining"] == 0, "Final name survived")
        require(receipt["host_plans"]["pr"] == 1, receipt["host_plans"])
        require(plans == 8, ("Missing SSSP host plan release", plans))
        np.testing.assert_array_equal(result.values, initial)
        rejected(ValueError, session.register_snapshot, "origin", path)
    if isinstance(path, Path):
        require(path.exists(), "Dropping a registration deleted the manifest")
    return {"versions": 9, "remaining": 0, "retired_parent_plans": plans}


def retention(paths, devices, policy, beta):
    graphs = {k: paths[k] for k in "ABC"}
    limits = eg.gpu.retention_budgets(graphs, beta)
    reference = {k: distances(graph(i)) for i, k in enumerate(graphs)}
    released = actions = requests = 0
    last = {}
    with eg.gpu.Session.native(
        graphs,
        devices=devices,
        policy=policy,
        beta=beta,
        output_mode="owned",
        inventory_mode="recheck",
    ) as s:
        for name in "ABACABCBCAAB" * 3:
            answer = check(s, name, "sssp", reference[name])
            requests += 1
            rec = answer.backend_metrics["resource_management"]
            require(rec["budgets"] == limits, "Device budgets")
            before = rec["before_retention"]["managed_resident_bytes"]
            after = rec["after_retention"]
            amount = before - after["managed_resident_bytes"]
            require(
                amount == sum(a["receipt"]["released_bytes"] for a in rec["actions"]),
                "Release receipts",
            )
            for action in rec["actions"]:
                require(
                    action.get("prediction_error_bytes", 0) == 0, "Closure capacity"
                )
            for row in after["per_device"]:
                require(
                    row["managed_resident_bytes"] <= limits[row["device_id"]],
                    "Capacity",
                )
            last = rec.get("history_stats", {})
            actions += len(rec["actions"])
            released += amount
    require(actions > 0 and released > 0, (actions, released))
    if policy == "closure":
        require(last["retained_call_count"] == 32, last)
    return {
        "policy": policy,
        "beta": beta,
        "budgets": limits,
        "requests": requests,
        "actions": actions,
        "released_bytes": released,
        "history": last.get("retained_call_count"),
    }


def run(base, devices, prepare_only=False, memory=False):
    directory = base / str(len(devices))
    directory.mkdir()
    paths = {}
    for i, name in enumerate("ABC"):
        g = eg.gpu.from_csr(*graph(i))

        def store(key, projection="stored", g=g):
            if memory:
                return g.prepare(devices=devices, graph_id=key, projection=projection)
            return g.write_partitions(
                directory / key, devices=devices, graph_id=key, projection=projection
            )

        paths[name] = store(name)
        if i == 0:
            paths["U"] = (
                paths["A"].topology(graph_id="U") if memory else store("U", "topology")
            )
            paths["W"] = store("W", "weak")
    for name, path in paths.items():
        document = path.document if memory else json.loads(Path(path).read_text())
        parts = document["partitions"]
        require([d["device_id"] for d in parts] == list(devices), name)
        if name != "W":
            require(
                all(p["adjacency_count"] == 512 // len(devices) for p in parts), name
            )
    if prepare_only:
        return {"devices": devices, "status": "inputs_only"}
    with eg.gpu.Session.native(paths, devices=devices, output_mode="owned") as s:
        pr = check(s, "U", "pr", None)
        residual(graph(0), pr.values, False)
        check(s, "W", "wcc", np.zeros(128))
    length = 512 // len(devices)
    options = [
        ("preserve", 0),
        ("patch", 1),
        ("copy_on_write", 1, True),
        ("threshold", length // 4),
        ("above_threshold", length // 4 + 1),
        ("replace", length),
        ("force_full", 1, False, "persistent_full"),
        ("force_copy", 1, False, "lazy_sparse_cow"),
    ]
    inputs = {k: paths[k] for k in ("A", "U")}
    rows = [transitions(inputs, devices, *case) for case in options]
    policies = ["lru", "closure_lru", "gdsf", "closure", "closure_refault"]
    checks = [retention(paths, devices, policy, 0.25) for policy in policies]
    checks += [retention(paths, devices, "closure", beta) for beta in (0, 0.5, 1)]
    return {
        "devices": devices,
        "memory": memory,
        "transitions": rows,
        "retention": checks,
        "sharing": physical_sharing(paths, devices),
        "reader": readers(paths["A"], devices),
        "rolling": rolling(paths["A"], devices),
        "status": "pass",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--counts", nargs="+", type=int, choices=[1, 2, 4, 8], default=[1]
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--memory", action="store_true", help="Prepare directly from memory"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="eggpu-check-") as tmp:
        results = [
            run(Path(tmp), tuple(range(n)), args.prepare_only, args.memory)
            for n in dict.fromkeys(args.counts)
        ]
    document = json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as out:
            print(document, file=out)
    else:
        print(document)


if __name__ == "__main__":
    main()
