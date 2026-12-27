"""Verify public native W2 signatures and BFS residency on allocated devices."""

import argparse
import json

from unittest.mock import patch

import numpy as np

import easygraph as eg


def require(condition, detail):
    if not condition:
        raise AssertionError(detail)


def run(width, planned):
    devices = tuple(range(width))
    n = max(8, width * 4)
    ids = np.arange(n)
    row = np.arange(n + 1)
    g = eg.gpu.from_csr(row, (ids + 1) % n, np.full(n, 2.0), directed=True)
    h = eg.gpu.from_csr(row, (ids - 1) % n, directed=True)
    execute = eg.gpu.Session.execute
    distinct, depth, signatures, views, traffic = [], [], [], [], []

    def observe(session, request, **kwargs):
        answer = execute(session, request, **kwargs)
        backend = session._backend
        controller = backend.controller
        metrics = answer.backend_metrics
        resource = metrics["resource_management"]
        stats = resource["history_stats"]
        distinct.append(stats["distinct_requests"])
        depth.append(stats["declared_lookahead"])
        signature = controller.history[-1]
        signatures.append(signature)
        delta = metrics["native_dynamic_patch"]["per_device_delta"]
        require(set(delta) == set(devices), "incomplete worker counters")
        traffic.append(
            {
                key: sum(worker.get(key, 0) for worker in delta.values())
                for key in ("patch_h2d_bytes", "weight_full_h2d_bytes", "cow_d2d_bytes")
            }
        )
        if len(distinct) in (1, 5):
            current = "graph-0" if not views else "version-1"
            require(
                signature
                == ("graph-0", "bfs", '{"source":0}', backend.snapshot_hashes[current]),
                signature,
            )
            meta = backend.metadata[answer.graph_id]
            physical = meta["id"], meta["generation"]
            owners, demand = {}, {}
            for worker in resource["after_retention"]["per_device"]:
                device = worker["device_id"]
                (owner,) = [
                    o["owner_id"]
                    for o in worker["owners"]
                    if o["kind"] == "view"
                    and o["algorithm"] == "bfs"
                    and (o["graph_id"], o["generation"]) == physical
                ]
                owners[device] = owner
                demand[device] = controller._demand(worker, [owner], union=True)[0]
            hits = {
                d["device_id"]: d["device_view_cache_hit"]
                for d in metrics["per_device"]
            }
            require(set(owners) == set(hits) == set(devices), hits)
            require(
                all(value == (3 if views else 2) for value in demand.values()), demand
            )
            if views:
                require(physical == views[0][0] and owners == views[0][1], physical)
                require(all(hits.values()), hits)
            views.append((physical, owners, hits, demand))
        return answer

    # Keep all views eligible for reuse even on devices with a large scratch pool.
    with patch.object(eg.gpu.Session, "execute", observe):
        result = eg.gpu.run(
            (g, h),
            "w2",
            backend="native",
            source=0,
            output="array",
            devices=devices,
            cache_bytes=width << 30,
            retention="planned" if planned else None,
            updates=[[(0, 1, 3)], [(0, 1, 5)]],
        )
    require(distinct == [1, 2, 3, 3, 4, 5, 5, 5], distinct)
    require(depth == ([0, 3, 2, 1, 0, 2, 1, 0] if planned else [0] * 8), depth)
    require(signatures[0][3] != signatures[4][3] == signatures[1][3], signatures)
    require(len(result.steps) == len(traffic) == 8, len(result.steps))
    require(traffic[1]["weight_full_h2d_bytes"] > 0, "missing first weight upload")
    for index, step in enumerate(result.steps):
        slot = index % 4
        require(
            step.operation == ("bfs", "sssp", "bfs", "sssp")[slot]
            and step.graph_index == int(slot == 2),
            step,
        )
        expected = ids if slot == 0 else (-ids) % n
        if slot in (1, 3):
            expected = np.where(ids, ids * 2 + (1 if index < 4 else 3), 0)[None, :]
        else:
            require(not any(traffic[index].values()), traffic[index])
        np.testing.assert_array_equal(step.value, expected)
        for key, value in traffic[index].items():
            require((getattr(step, key) or 0) == value, (index, key))
    for key in traffic[0]:
        require(result.cache[key] == sum(t[key] for t in traffic), key)
    require(
        result.steps[4].new_input_bytes == 0 and result.steps[4].reused_input_bytes > 0,
        result.steps[4],
    )
    return dict(
        devices=devices,
        planned=planned,
        distinct_requests=distinct,
        declared_lookahead=depth,
        signatures=signatures,
        traffic=traffic,
        bfs_physical=views[0][0],
        bfs_revisit_hits=views[1][2],
        bfs_revisit_demand=views[1][3],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", nargs="+", type=int, default=[1])
    args = parser.parse_args()
    for count in args.counts:
        if count <= 0:
            parser.error("GPU counts must be positive")
        for planned in (False, True):
            print(json.dumps(run(count, planned), allow_nan=False), flush=True)
