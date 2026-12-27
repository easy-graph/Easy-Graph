"""Validate resident PageRank starts, including partial GPU eviction.

Run in an otherwise unused process, using assigned logical device IDs.
Only test data created in this process is evicted. No host graph files.
"""

import argparse
import json
import os

import cpp_easygraph as cpp
import numpy as np

import easygraph as eg


def verify(devices, policy):
    n = 271
    rng = np.random.default_rng(772)
    a = np.zeros((n, n))
    rows, cols = rng.integers(0, n - 4, (2, 2601))
    a[rows, cols] = rng.integers(1, 65, size=len(rows))
    np.fill_diagonal(a, 0)

    def graph(values, key):
        u, v = np.nonzero(values)
        offsets = np.cumsum(np.r_[0, np.bincount(u, minlength=n)], dtype=np.int32)
        g = eg.gpu.from_csr(offsets, v.astype(np.int32), values[u, v], directed=True)
        return g.prepare(graph_id=key, devices=devices, partition="work")

    def solve(values):
        p = values.copy()
        p[p.sum(1) == 0] = 1.0
        p /= p.sum(1)[:, None]
        return np.linalg.solve(np.eye(n) - 0.85 * p.T, np.full(n, 0.15 / n))

    first = graph(a, "resident-a")
    second = graph(a.T, "resident-b")
    refs = (solve(a), solve(a.T))
    assert np.abs(refs[0] - refs[1]).sum() > 0.1
    active = policy != "per_view"
    records = []
    kwargs = dict(alpha=0.85, max_iterations=500, tolerance=1e-12 / n, devices=devices)
    op = cpp.cpp_egmgpu_partitioned_pagerank
    ticket = cpp._ResidentRank()

    def trial(previous, label, expect=False, index=0):
        snap = (first, second)[index]
        raw = op(snap._native, resident_start=previous, **kwargs)
        count = raw["initial_rank_resident_bytes"]
        actual = raw["values_dense"]
        error = float(np.abs(refs[index] - actual).sum())
        assert raw["converged"] and error < 8e-12, (label, error)
        assert raw["initial_rank_h2d_bytes"] == 0
        assert count == (8 * n if expect and active else 0), (policy, label, count)
        assert (raw["iterations"] == 1) == bool(count), (label, raw["iterations"])
        records.append(
            dict(
                case=label,
                version=index,
                iterations=raw["iterations"],
                error=error,
                reused=count,
            )
        )
        return raw["_resident_start"]

    with eg.gpu.Session.native({"a": first, "b": second}, devices=devices) as session:
        initial = trial(ticket, "empty")
        current = trial(initial, "live", True)
        trial(initial, "stale")
        # One ordinary per-worker claim changes the lease epoch.
        if policy == "per_worker":
            current = trial(ticket, "before_ordinary")
            op(first._native, **kwargs)
            trial(current, "interrupted")
        current = trial(ticket, "fresh")
        if active:
            before = session.inventory()["per_device"]
            ids = [
                o["owner_id"]
                for row in before
                if int(row["device_id"]) == devices[-1]
                for o in row["owners"]
                if o["kind"] == "workspace" and o["algorithm"] == "pr"
            ]
            assert len(ids) == 1, ids
            cpp.cpp_egmgpu_managed_evict(ids, devices, release_idle=False)
            after = session.inventory()["per_device"]
            remain = [
                o["owner_id"]
                for row in after
                for o in row["owners"]
                if o["kind"] == "workspace" and o["algorithm"] == "pr"
            ]
            assert len(remain) == len(devices) - 1 and ids[0] not in remain, remain
            current = trial(current, "one_missing")
        current = trial(current, "recovered", True)
        current = trial(current, "new_order", index=1)
        current = trial(current, "new_order_live", True, index=1)
        for extra in [
            dict(initial_f64=np.full(n, 1 / n).tobytes(), resident_start=current),
            dict(resident_start={}),
        ]:
            try:
                op(second._native, **kwargs, **extra)
            except (ValueError, TypeError):
                pass
            else:
                raise AssertionError("invalid seed accepted")
        failed = op(
            first._native,
            resident_start=ticket,
            **dict(kwargs, max_iterations=1, tolerance=1.0e-30),
        )
        assert not failed["converged"]
        trial(failed["_resident_start"], "unconverged")
        # Race two claims on one opaque token. Only the first can consume
        # it, even if Python receives the two results in reverse order.
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        races = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            for round_id in range(12):
                seed = op(first._native, resident_start=ticket, **kwargs)
                barrier = Barrier(2)

                def claim(index, prior):
                    barrier.wait(timeout=30)
                    return op(
                        (first, second)[index]._native, resident_start=prior, **kwargs
                    )

                both = list(pool.map(claim, [0, 0], [seed["_resident_start"]] * 2))
                hits = sum(r["initial_rank_resident_bytes"] > 0 for r in both)
                assert hits == int(active), (round_id, hits)
                for r in both:
                    assert np.abs(refs[0] - r["values_dense"]).sum() < 8.0e-12
                    assert (r["iterations"] == 1) == bool(
                        r["initial_rank_resident_bytes"]
                    )
                # The two graphs have different rank vectors. Resuming a
                # buffer that a different graph has overwritten would show
                # up here as a false one-step convergence claim.
                barrier = Barrier(2)
                pair = list(pool.map(claim, [0, 1], [ticket, ticket]))
                index = round_id % 2
                resumed = op(
                    (first, second)[index]._native,
                    resident_start=pair[index]["_resident_start"],
                    **kwargs,
                )
                reuse = resumed["initial_rank_resident_bytes"]
                assert reuse in (0, n * 8 if active else 0)
                assert bool(reuse) == (resumed["iterations"] == 1)
                assert np.abs(refs[index] - resumed["values_dense"]).sum() < 8.0e-12
                races.append(dict(same_graph_hits=hits, mixed_graph_reuse=reuse))
        last = trial(ticket, "before_close")
    with eg.gpu.Session.native({"a": first}, devices=devices):
        trial(last, "closed")
    return dict(devices=devices, policy=policy, n=n, records=records, races=races)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", type=int, nargs="+", required=True)
    devices = tuple(parser.parse_args().devices)
    if min(devices) < 0 or len(devices) != len(set(devices)):
        parser.error("Use distinct logical devices")
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    key = "EGMGPU_WORKSPACE_POLICY"
    saved = os.environ.get(key)
    try:
        for value in (None, "per_worker", "per_view"):
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
            print(json.dumps(verify(devices, value or "default")), flush=True)
    finally:
        if saved is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = saved
